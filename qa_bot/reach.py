"""Where a run may connect when it must stay on the public internet.

A run's browser opens whatever a page, a redirect or a script names, and the
probe before it follows redirects. A service that tests other people's sites
must never let that include its own side of the network: the services on its
loopback, the cloud's metadata address, the private network around it, and
its own public address on any port but the web's.

Checking the target URL cannot promise that. A public page redirects inward,
a script fetches inward, and a public name can resolve inward the second time
it is asked. So the rule sits where connections are made, in one function:
``public_addresses`` resolves a name and refuses unless every address it
resolves to is public, and its callers connect to an address it returned,
by number, never to the name again.

Two callers, the only code in a public-only run that opens a connection
because a page or a target URL said so:

- ``Door`` is a SOCKS5 proxy on loopback (``open_public`` behind it). The
  run's Chromium is launched with it as its proxy (``launch_options``) and
  hands it each host unresolved. tests/test_reach.py drives a real Chromium
  at a page that reaches inward by navigation, redirect, image, frame,
  fetch, beacon, WebSocket, service worker, WebRTC and WebTransport.
- ``public_only_transport`` is the same rule for httpx: the pre-flight probe
  and each redirect it follows.

What "public" means is ``is_public``; what may be connected to is
``may_connect``. The run's own model calls and the Testmail client go to
fixed hosts and do not come through here. The rule is about what a page can
make the browser do; it does not confine a browser process that has itself
been taken over.

A door holds what its browser's pages make it hold: sockets, lookups in
flight, bytes on their way. So a run's door is a process of its own
(``DoorProcess``, which runs this file), not part of the process every run
on a server shares: it has its own limit on open files, starts without the
server's environment, and ends with the run or with the server, whichever
is first. Nothing in this file's top level may import outside the standard
library, since the file is run alone.
"""

import asyncio
import errno
import ipaddress
import logging
import os
import socket
import struct
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Awaitable, Callable, Iterator, Optional

logger = logging.getLogger(__name__)

# Making one connection, over all of a name's addresses: the browser's own
# navigation budget, so the door gives up no sooner than the browser would.
CONNECT_TIMEOUT_SECONDS = 30.0
# An address with another still to try: a dead one must not hold the next up
# for long (a site whose IPv6 address goes nowhere still has to load from its
# IPv4 one). The last address gets whatever is left of the whole.
ONE_ADDRESS_SECONDS = 6.0
RESOLVE_TIMEOUT_SECONDS = 10.0
# A client of the door that connects and then says nothing.
HANDSHAKE_TIMEOUT_SECONDS = 10.0
# After a site has finished sending, how long the browser has to hang up; and
# how long a connection that is over has to send what is already written.
LINGER_SECONDS = 10.0
# How long the door waits for a site to make room for what the browser is
# sending it.
SITE_STALL_SECONDS = 60.0
# Connections one door carries at once, two open files each.
MAX_CONNECTIONS = 1024
# Open files a door's process may hold beyond its connections' (its listening
# socket, lookups in flight, connections being turned away).
SPARE_OPEN_FILES = 512
# A door's process that has not said where it listens.
DOOR_START_SECONDS = 15.0
# Lookups one door runs at once; a browser opens about this many connections
# through a proxy at a time.
DOOR_LOOKUP_THREADS = 32
PROBE_LOOKUP_THREADS = 16
# Refused hosts a door remembers, to log each once.
MAX_REFUSED_NOTED = 100
# This machine's own address is public only where the public sees it too.
WEB_PORTS = (80, 443)

# An IPv4 address written as an IPv6 one (IPv4-mapped, or NAT64's well-known
# prefix) ends up at the IPv4 address, so that is the one that has to be public.
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
# 6to4 and Teredo tunnel to an IPv4 address held inside the IPv6 one. Both
# are long retired, so they are refused whole, by name: which of them Python
# calls non-global has changed between versions.
_TUNNELS = (ipaddress.ip_network("2002::/16"), ipaddress.ip_network("2001::/32"))
# Every other public IPv6 address is global unicast. Outside it lie loopback,
# link-local, unique-local, the retired site-local and "IPv4-compatible"
# forms and multicast, not all of which Python calls non-global.
_GLOBAL_UNICAST_V6 = ipaddress.ip_network("2000::/3")


class NotPublic(OSError):
    """A name or address that is not, or not only, on the public internet."""


def is_public(address: str) -> bool:
    """Whether ``address`` (an IP address as text) is on the public internet.

    False for loopback, private, link-local (the metadata address), shared
    (carrier NAT), reserved, multicast, unspecified and documentation ranges,
    for an IPv6 address that stands for a non-public IPv4 one or tunnels to
    any, and for anything that is not an IP address at all.
    """
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if ip.version == 6:
        inner = ip.ipv4_mapped
        if inner is None and ip in _NAT64:
            inner = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if inner is not None:
            ip = inner
        elif ip not in _GLOBAL_UNICAST_V6 or any(ip in tunnel for tunnel in _TUNNELS):
            return False
    return ip.is_global and not ip.is_multicast


def is_own(address: str) -> bool:
    """Whether ``address`` is one of this machine's own.

    Asked of the kernel: a socket can be bound only to an address the machine
    has (nothing is sent). On a host set to bind addresses it does not have
    (``ip_nonlocal_bind``) every address reads as its own, and runs there
    reach the web ports only.
    """
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    try:
        with socket.socket(socket.AF_INET6 if ip.version == 6 else socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.bind((str(ip), 0))
            return True
    except OSError as error:
        # Not this machine's, or a kind of address it does not have at all.
        # Any other failure (no file to spare, say) is no answer, and reads as
        # the machine's own: the narrower side of the rule.
        return error.errno not in (errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT)


def may_connect(address: str, port: int) -> bool:
    """The rule: a public address, and not this machine's own except on the
    web ports. The machine's own public address is reached over loopback,
    past any firewall, so a service there that listens on every interface
    would otherwise be open to a run; on 80 and 443 a run sees what anyone
    on the internet sees (the sites this machine itself serves stay
    testable)."""
    return is_public(address) and (port in WEB_PORTS or not is_own(address))


Allow = Callable[[str, int], bool]


def was_refused(error: Optional[BaseException]) -> bool:
    """Whether ``error`` came, at any remove, from a NotPublic refusal (httpx
    and httpcore each wrap what the layer below raised)."""
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, NotPublic):
            return True
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return False


Resolver = Callable[[str, int], Awaitable[list[tuple]]]


class Lookups:
    """Name lookups in threads of their own.

    Not the event loop's ``getaddrinfo`` or its default executor, which the
    whole process shares: the server runs on uvloop, where two names that are
    slow to fail would hold up every other lookup in it. The probes have
    these threads to themselves, and so does each door.
    """

    def __init__(self, threads: int):
        self._threads = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="qa-bot-lookup")

    async def __call__(self, host: str, port: int) -> list[tuple]:
        """(family, sockaddr) for every address of ``host``, in the system's order."""
        lookup = partial(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
        try:
            infos = await asyncio.get_running_loop().run_in_executor(self._threads, lookup)
        except UnicodeError as error:  # a label too long or empty: not a name at all
            raise OSError(f"{host!r} cannot be looked up") from error
        return [(family, sockaddr) for family, _type, _proto, _name, sockaddr in infos]

    def close(self) -> None:
        self._threads.shutdown(wait=False, cancel_futures=True)


_probe_lookups: Optional[Lookups] = None


async def _resolve(host: str, port: int) -> list[tuple]:
    """The lookup for callers with no door of their own: the probe."""
    global _probe_lookups
    if _probe_lookups is None:
        _probe_lookups = Lookups(PROBE_LOOKUP_THREADS)
    return await _probe_lookups(host, port)


async def public_addresses(
    host: str, port: int, *, allow: Allow = may_connect, resolve: Resolver = _resolve,
) -> list[tuple]:
    """The addresses to try for ``host``, each already checked.

    Raises NotPublic unless every address the name resolves to is allowed: a
    name that answers with one public and one inside address is how a
    connection is walked inward, so it is refused whole. Raises OSError when
    the name does not resolve.
    """
    if not host:
        raise NotPublic("no host")
    found = await asyncio.wait_for(resolve(host, port), RESOLVE_TIMEOUT_SECONDS)
    addresses = list(dict.fromkeys(found))
    if not addresses:
        raise OSError(f"{host} has no address")
    for _family, sockaddr in addresses:
        if not allow(sockaddr[0], port):
            raise NotPublic(f"{host} is not a public address")
    return addresses


def time_for_each(count: int, total: float) -> Iterator[float]:
    """How long each of ``count`` addresses may take to connect, asked for
    one at a time as they are tried: ``ONE_ADDRESS_SECONDS`` while another is
    still to come, what is left of ``total`` for the last, and nothing more
    once ``total`` is spent."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + total
    for index in range(count):
        left = deadline - loop.time()
        if left <= 0:
            return
        yield left if index == count - 1 else min(ONE_ADDRESS_SECONDS, left)


async def open_public(
    host: str, port: int, *, allow: Allow = may_connect, resolve: Resolver = _resolve,
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """A TCP connection to ``host``, made to an address that was checked.

    The connection is made to an address ``public_addresses`` returned, by
    number, so the name is never resolved a second time between the check and
    the connection.
    """
    last_error: Optional[BaseException] = None
    addresses = await public_addresses(host, port, allow=allow, resolve=resolve)
    for (family, sockaddr), limit in zip(addresses, time_for_each(len(addresses), CONNECT_TIMEOUT_SECONDS)):
        try:
            return await asyncio.wait_for(asyncio.open_connection(sockaddr[0], port, family=family), limit)
        except (OSError, asyncio.TimeoutError) as error:
            last_error = error
    raise OSError(f"could not connect to {host}: {last_error}")


# SOCKS5 (RFC 1928) reply codes the door sends.
_GRANTED, _FAILED, _NOT_ALLOWED, _HOST_UNREACHABLE, _COMMAND_UNSUPPORTED, _ADDRESS_UNSUPPORTED = 0, 1, 2, 4, 7, 8


def launch_options(port: int) -> dict:
    """What Chromium is launched with so that the door on ``port`` is its
    only way out.

    ``<-loopback>`` takes away Chromium's built-in exceptions, under which
    loopback and link-local addresses, the very ones this is for, skip a
    proxy. Playwright adds it by default; it is written here so the rule does
    not rest on a default. WebRTC is the one thing in a page that would still
    send packets (UDP) straight to an address the page names, so it is held
    to the proxy as well; WebTransport already is.
    """
    if not port:
        raise RuntimeError("the door is not open")
    return {
        "proxy": {"server": f"socks5://127.0.0.1:{port}", "bypass": "<-loopback>"},
        "args": ["--force-webrtc-ip-handling-policy=disable_non_proxied_udp"],
    }


class Door:
    """The only way out for a public-only run's browser.

    A SOCKS5 proxy on a loopback port of its own. It takes CONNECT requests
    without authentication (it only ever leads outward, so it gives a local
    process nothing it lacks), opens each through ``open_public`` and then
    copies bytes both ways (``_carry`` says when a connection is over). UDP
    and BIND are refused, and so is a connection beyond ``max_connections``.

    A connection is one task, counted from its first byte until both its
    sockets are shut, and ``close`` ends every one. A run is given a door
    through ``DoorProcess``.
    """

    def __init__(
        self, *, allow: Allow = may_connect, resolve: Optional[Resolver] = None,
        max_connections: int = MAX_CONNECTIONS,
    ):
        self._allow = allow
        self._given_resolve = resolve
        self._lookups: Optional[Lookups] = None
        self._max_connections = max_connections
        self._server: Optional[asyncio.AbstractServer] = None
        self._connections: set[asyncio.Task] = set()
        self.port: Optional[int] = None
        # Hosts refused as not public, for the log: once each, the first
        # MAX_REFUSED_NOTED of them (a page can name any number)
        self.refused: set[str] = set()
        self._said_full = False

    async def start(self) -> None:
        if self._given_resolve is None:
            self._lookups = Lookups(DOOR_LOOKUP_THREADS)
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server = None
        connections = list(self._connections)
        for task in connections:
            task.cancel()
        if connections:
            await asyncio.gather(*connections, return_exceptions=True)
        if self._lookups is not None:
            self._lookups.close()
            self._lookups = None

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if len(self._connections) >= self._max_connections:
            if not self._said_full:
                self._said_full = True
                logger.warning("The door is carrying %d connections; more are turned away", self._max_connections)
            writer.transport.abort()
            return
        task = asyncio.current_task()
        self._connections.add(task)
        to_site: Optional[asyncio.StreamWriter] = None
        try:
            target = await asyncio.wait_for(self._handshake(reader, writer), HANDSHAKE_TIMEOUT_SECONDS)
            if target is not None:
                host, port = target
                try:
                    from_site, to_site = await open_public(
                        host, port, allow=self._allow, resolve=self._given_resolve or self._lookups
                    )
                except NotPublic:
                    self._note_refused(host)
                    await self._reply(writer, _NOT_ALLOWED)
                except (OSError, asyncio.TimeoutError):
                    await self._reply(writer, _HOST_UNREACHABLE)
                else:
                    await self._reply(writer, _GRANTED)
                    await _carry(reader, writer, from_site, to_site)
            await _send_the_rest(writer, to_site)
        except (asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError, OSError):
            pass  # the browser or the site hung up mid-way: nothing to report
        finally:
            # Shut at once, sent or not, and only then uncounted: close()
            # would wait for a peer that never reads, with nothing counting it.
            for end in (writer, to_site):
                if end is not None and end.transport.get_extra_info("socket").fileno() != -1:
                    end.transport.abort()
            self._connections.discard(task)

    async def _handshake(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> Optional[tuple[str, int]]:
        """Read the greeting and the request; the host and port asked for, or
        None when the request was answered with a refusal."""
        version, method_count = await reader.readexactly(2)
        methods = await reader.readexactly(method_count)
        if version != 5 or 0 not in methods:
            writer.write(b"\x05\xff")
            await writer.drain()
            return None
        writer.write(b"\x05\x00")
        await writer.drain()
        version, command, _reserved, kind = await reader.readexactly(4)
        if kind == 1:
            host = socket.inet_ntop(socket.AF_INET, await reader.readexactly(4))
        elif kind == 4:
            host = socket.inet_ntop(socket.AF_INET6, await reader.readexactly(16))
        elif kind == 3:
            raw = await reader.readexactly((await reader.readexactly(1))[0])
            try:
                host = raw.decode("ascii")
            except UnicodeDecodeError:
                await self._reply(writer, _ADDRESS_UNSUPPORTED)
                return None
        else:
            await self._reply(writer, _ADDRESS_UNSUPPORTED)
            return None
        (port,) = struct.unpack(">H", await reader.readexactly(2))
        if version != 5 or command != 1:  # CONNECT only
            await self._reply(writer, _COMMAND_UNSUPPORTED)
            return None
        return host, port

    @staticmethod
    async def _reply(writer: asyncio.StreamWriter, code: int) -> None:
        writer.write(bytes([5, code, 0, 1]) + bytes(6))
        await writer.drain()

    def _note_refused(self, host: str) -> None:
        if host in self.refused or len(self.refused) >= MAX_REFUSED_NOTED:
            return
        self.refused.add(host)
        logger.warning("Refused a connection to %r: not a public address", host)
        if len(self.refused) == MAX_REFUSED_NOTED:
            logger.warning("Refused %d hosts so far; further ones are not logged", MAX_REFUSED_NOTED)


async def _carry(
    from_browser: asyncio.StreamReader, to_browser: asyncio.StreamWriter,
    from_site: asyncio.StreamReader, to_site: asyncio.StreamWriter,
) -> None:
    """Copy both ways until the connection is over. It is over when the
    browser's side ends, whatever the site still has to say (a browser does
    not send, stop sending and go on reading, and a site that never hangs up
    must not hold the connection open); when the door has waited
    ``SITE_STALL_SECONDS`` for the site to make room for what the browser
    sent (while it waits, the browser's side is not being read, so its end
    would go unseen); and ``LINGER_SECONDS`` after the site's side ends, by
    when the browser has been told and has hung up."""
    # Nothing meant for the browser waits in this process: the site's end is
    # seen only once all it said before is with the kernel, so a browser slow
    # to read loses none of it when the connection is over.
    to_browser.transport.set_write_buffer_limits(0)
    outward = asyncio.ensure_future(_copy(from_browser, to_site, SITE_STALL_SECONDS))
    inward = asyncio.ensure_future(_copy(from_site, to_browser))
    try:
        await asyncio.wait({outward, inward}, return_when=asyncio.FIRST_COMPLETED)
        if not outward.done():
            await asyncio.wait({outward}, timeout=LINGER_SECONDS)
    finally:
        for direction in (outward, inward):
            direction.cancel()
        await asyncio.gather(outward, inward, return_exceptions=True)


async def _copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, patience: Optional[float] = None) -> None:
    """Copy one direction until its sender is done, then tell the receiver so.
    Waiting ``patience`` seconds for the receiver to make room ends it too."""
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await asyncio.wait_for(writer.drain(), patience)
    finally:
        if writer.can_write_eof() and not writer.is_closing():
            try:
                writer.write_eof()
            except OSError:
                pass


async def _send_the_rest(*ends: Optional[asyncio.StreamWriter]) -> None:
    """Close each end, giving what is written to it and not yet sent
    ``LINGER_SECONDS`` to go."""
    closing = [end for end in ends if end is not None]
    for end in closing:
        end.close()
    await asyncio.wait_for(
        asyncio.gather(*(end.wait_closed() for end in closing), return_exceptions=True), LINGER_SECONDS
    )


class DoorProcess:
    """A ``Door`` in a process of its own: what a run's browser is given.

    The door's process holds whatever the run's pages make a door hold, so
    the process every run shares holds none of it. It is this file run alone
    (``python -I``, with none of this process's environment), it may have
    ``2 * MAX_CONNECTIONS + SPARE_OPEN_FILES`` files open, and it ends when
    ``kill`` is called or when this process is gone, whichever is first.
    """

    def __init__(self):
        self._process: Optional[asyncio.subprocess.Process] = None
        self.port: Optional[int] = None
        self._killed = False

    async def start(self) -> None:
        # Its whole environment, named here. Never an empty mapping, which an
        # event loop may read as "no environment given" and fill with its own.
        its_own = {"QA_BOT_DOOR": "1"}
        if "SYSTEMROOT" in os.environ:  # Windows sockets need it
            its_own["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        self._process = await asyncio.create_subprocess_exec(
            sys.executable, "-I", os.path.abspath(__file__),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, env=its_own,
        )
        try:
            if self._killed:
                raise RuntimeError("the door was ended while it was starting")
            said = await asyncio.wait_for(self._process.stdout.readline(), DOOR_START_SECONDS)
            self.port = int(said)
        except BaseException as error:  # a cancelled start too: the process is never left behind
            await self.close()  # the kill comes before the wait
            if isinstance(error, (asyncio.TimeoutError, ValueError)):
                raise RuntimeError("the door's process did not open a door") from error
            raise

    def kill(self) -> Optional[asyncio.subprocess.Process]:
        """End the process. Nothing here waits, so nothing can come between a
        caller and it: an ending that is cut short has still ended the door.
        The event loop collects the ended process by itself."""
        process, self._process, self.port, self._killed = self._process, None, None, True
        if process is not None:
            try:
                process.kill()
            except ProcessLookupError:
                pass  # it had ended already
            process.stdin.close()
        return process

    async def close(self) -> None:
        """``kill``, and wait until the process is gone."""
        process = self.kill()
        if process is not None:
            await process.wait()


def _limit_open_files() -> int:
    """Set this process's limit on open files to what a door needs, and
    return the connections it can then carry."""
    try:
        import resource
    except ImportError:  # Windows has no such limit
        return MAX_CONNECTIONS
    wanted = 2 * MAX_CONNECTIONS + SPARE_OPEN_FILES
    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    allowed = wanted if hard == resource.RLIM_INFINITY else min(hard, wanted)
    resource.setrlimit(resource.RLIMIT_NOFILE, (allowed, hard))
    return max(1, min(MAX_CONNECTIONS, (allowed - SPARE_OPEN_FILES) // 2))


def _end_with_stdin() -> None:
    """Whoever started this process holds the other end of its standard
    input and never writes to it, so it ends when they close it or die."""
    try:
        sys.stdin.buffer.read()
    finally:
        os._exit(0)


async def _a_door_until_killed(max_connections: int) -> None:
    door = Door(max_connections=max_connections)
    await door.start()
    print(door.port, flush=True)
    await asyncio.Event().wait()


def main() -> None:
    """``DoorProcess``'s other half: a door on the rule, with this process's
    own limits, for as long as standard input stays open. The first line of
    standard output is its port; the log goes to standard error."""
    logging.basicConfig(level=logging.WARNING, format="qa-bot door: %(message)s")
    max_connections = _limit_open_files()
    threading.Thread(target=_end_with_stdin, daemon=True).start()
    asyncio.run(_a_door_until_killed(max_connections))


def public_only_transport(verify=True, *, allow: Allow = may_connect, resolve: Resolver = _resolve):
    """An httpx transport whose every connection, redirects included, goes
    only to an address that ``public_addresses`` has checked.

    httpx has no public hook for how a connection is made; httpcore, under
    it, does (``network_backend``). So this builds httpx's own transport and
    gives it a pool with that backend. If httpx ever stops keeping its pool
    in ``_pool``, this raises rather than hand back a transport that checks
    nothing.
    """
    import httpcore
    import httpx

    class PublicOnly(httpcore.AsyncNetworkBackend):
        def __init__(self):
            self._inner = httpcore.AnyIOBackend()

        async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            try:
                addresses = await public_addresses(host, port, allow=allow, resolve=resolve)
            except NotPublic as error:
                raise httpcore.ConnectError(str(error)) from error
            except (asyncio.TimeoutError, TimeoutError) as error:  # a slow lookup is slow, not absent: what asked may try again
                raise httpcore.ConnectTimeout(f"could not look up {host} in time") from error
            except OSError as error:
                raise httpcore.ConnectError(str(error) or type(error).__name__) from error
            last_error: Exception = httpcore.ConnectTimeout(f"could not connect to {host} in time")
            limits = time_for_each(len(addresses), timeout or CONNECT_TIMEOUT_SECONDS)
            for (_family, sockaddr), limit in zip(addresses, limits):
                try:
                    return await self._inner.connect_tcp(
                        sockaddr[0], port, timeout=limit,
                        local_address=local_address, socket_options=socket_options,
                    )
                except (httpcore.ConnectError, httpcore.ConnectTimeout) as error:
                    last_error = error
            raise last_error

        async def connect_unix_socket(self, path, timeout=None, socket_options=None):
            raise httpcore.ConnectError("not a public address")

        async def sleep(self, seconds):
            await self._inner.sleep(seconds)

    transport = httpx.AsyncHTTPTransport(verify=verify)
    if not isinstance(getattr(transport, "_pool", None), httpcore.AsyncConnectionPool):
        raise RuntimeError("httpx no longer keeps its connection pool where reach.py replaces it")
    transport._pool = httpcore.AsyncConnectionPool(
        ssl_context=httpx.create_ssl_context(verify=verify),
        network_backend=PublicOnly(),
    )
    return transport


if __name__ == "__main__":
    main()
