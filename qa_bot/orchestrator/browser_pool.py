"""Browser pool for managing isolated browser contexts per flow."""

import asyncio
import base64
import logging
from typing import Callable, Optional
from urllib.parse import urlparse, urlunparse

from playwright.async_api import async_playwright, Browser, BrowserContext, Playwright

from qa_bot.config import IGNORE_HTTPS_ERRORS


def strip_url_credentials(url: str) -> str:
    """Strip embedded credentials from a URL.

    http://user:pass@host/path → http://host/path
    """
    try:
        parsed = urlparse(url)
        if parsed.username or parsed.password:
            # Reconstruct netloc without credentials
            netloc = parsed.hostname or ''
            if parsed.port:
                netloc += f':{parsed.port}'
            return urlunparse(parsed._replace(netloc=netloc))
        return url
    except Exception:
        return url


def url_origin(url: str) -> str:
    """The origin of a web URL as the browser computes it:
    ``scheme://host[:port]``, lower-cased, without userinfo, path or a
    default port (``https://User:pw@Example.com:443/x`` ->
    ``https://example.com``). "" for anything that is not http(s).
    """
    try:
        parsed = urlparse(str(url or "").strip())
        scheme = parsed.scheme.lower()
        host = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:  # malformed port
        return ""
    if scheme not in ("http", "https") or not host:
        return ""
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    default_port = 443 if scheme == "https" else 80
    return f"{scheme}://{host}" + (f":{port}" if port and port != default_port else "")


logger = logging.getLogger(__name__)


# Default timeout for element actions (click, fill, screenshot, etc.).
# Playwright's built-in default is 30s, which means a single stale ref or
# permanently-covered element silently burns 30s of the exploration budget.
# 10s is enough for slow-but-working pages while keeping failures cheap.
DEFAULT_ACTION_TIMEOUT_MS = 10_000

# Navigations legitimately take longer than element actions (full page loads
# over slow CDNs), so keep them at Playwright's 30s default.
DEFAULT_NAVIGATION_TIMEOUT_MS = 30_000

# User-Agent applied to every browser context. The preflight probe reuses
# this exact string so it fails iff the real browser would (a WAF that
# blocks this UA blocks both), rather than getting through on a default
# httpx UA and then having the browser blocked.
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 QABot/1.0"
)


# Permissions to auto-grant to all browser contexts
# This prevents permission prompts from blocking automation
AUTO_GRANT_PERMISSIONS = [
    "geolocation",
    "notifications",
    "camera",
    "microphone",
    "clipboard-read",
    "clipboard-write",
]


class BrowserPool:
    """
    Manages browser resources for flow-based exploration.

    Each flow gets its own isolated browser context, which means:
    - No state leakage between flows
    - Independent cookies/localStorage per flow
    - Checkpoints can be restored with full browser state
    """

    def __init__(
        self,
        max_pages: int = 10,
        headless: bool = True,
        viewport_width: int = 1280,
        viewport_height: int = 720,
        on_disconnected: Optional[Callable[[], None]] = None,
        public_only: bool = False,
    ):
        """``on_disconnected`` is called (sync, once) when the browser goes
        away on its own: a Chromium crash, an OOM kill. Never for stop().
        Until 2026-11-07 nothing listened, so every later
        create_isolated_context failed, each remaining flow failed twice,
        and the report read as site failures (state-machines.md OPS-2)."""
        self.max_pages = max_pages
        self.headless = headless
        self.viewport = {"width": viewport_width, "height": viewport_height}
        self._on_disconnected = on_disconnected
        # A run that must stay on the public internet: its browser is
        # launched behind a door that opens no other connection (qa_bot/reach.py).
        self.public_only = public_only
        self._door = None

        self._playwright: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._lock = asyncio.Lock()
        self._started = False
        self._closing = False  # our own teardown: its disconnect is expected

    async def start(self):
        """Initialize Playwright and launch browser.

        If browser launch fails after Playwright started, the partial state
        is cleaned up before re-raising so the Playwright driver process
        doesn't leak (stop() would otherwise see _started=False and bail).
        """
        async with self._lock:
            if self._started:
                return

            try:
                self._closing = False
                self._playwright = await async_playwright().start()
                launch_options = {}
                if self.public_only:
                    from qa_bot import reach

                    door = self._door = reach.DoorProcess()
                    await door.start()  # raises if stop() ended the door meanwhile
                    launch_options = reach.launch_options(door.port)
                self._browser = await self._playwright.chromium.launch(
                    headless=self.headless, **launch_options
                )
                self._browser.on("disconnected", self._handle_disconnected)
            except Exception:
                await self._teardown()
                raise
            self._started = True

    def _handle_disconnected(self, *_args):
        """Playwright's ``disconnected`` event: unexpected unless we closed it."""
        if self._closing:
            return
        self._started = False  # create_isolated_context now says why
        logger.error("Browser disconnected mid-run (crashed or killed)")
        if self._on_disconnected is not None:
            self._on_disconnected()

    def end_door(self):
        """Kill the door's process, first in any ending and without waiting.

        Everything after this in an ending can be cut short or fail, so it
        waits for nothing: a run's cleanup calls it before anything else,
        and so do stop() and a start that fails.
        """
        door, self._door = self._door, None
        if door is not None:
            door.kill()

    async def _teardown(self):
        """Close the browser and stop Playwright, swallowing cleanup errors.

        Must be called while holding self._lock.
        """
        self._closing = True
        self.end_door()
        if self._browser:
            try:
                await self._browser.close()
            except Exception:
                logger.warning("Error closing browser during teardown", exc_info=True)
            self._browser = None

        if self._playwright:
            try:
                await self._playwright.stop()
            except Exception:
                logger.warning("Error stopping Playwright during teardown", exc_info=True)
            self._playwright = None

        self._started = False

    async def stop(self):
        """Close browser and stop Playwright.

        Also cleans up partially-started state (e.g. Playwright running but
        browser launch failed), so callers can always safely call stop().
        """
        self.end_door()  # before the lock, which a start or stop still under way holds
        async with self._lock:
            if self._browser is None and self._playwright is None:
                self._started = False
                return

            await self._teardown()

    async def create_isolated_context(
        self,
        storage_state: Optional[dict] = None,
        http_auth: Optional[dict] = None,
    ) -> BrowserContext:
        """
        Create a new isolated browser context for a flow.

        Each flow gets its own context to prevent cross-flow state
        contamination (e.g., one flow logging out affecting another).

        Args:
            storage_state: Optional storage state to restore (from checkpoint).
                          If None, creates a fresh context.
            http_auth: Optional HTTP Basic Auth, as SharedFlowState keeps it:
                      {'username', 'password', 'target_url'}. The credentials
                      are only ever given to the target URL's origin, both
                      ways they are sent: Playwright's http_credentials
                      (answers 401 challenges; the initial navigation needs
                      it) with ``origin`` set, and the proactive
                      Authorization header (``apply_http_auth``). Without
                      ``origin`` Playwright answers ANY site's challenge — a
                      third-party iframe or a redirect would get the pair.
                      No derivable origin, no credentials.

        Returns:
            A new BrowserContext that is independent of other contexts.
        """
        if not self._started:
            raise RuntimeError("BrowserPool not started. Call start() first.")

        if IGNORE_HTTPS_ERRORS:
            logger.info("Creating browser context with HTTPS error bypass enabled")

        origin = url_origin(http_auth.get("target_url", "")) if http_auth else ""
        if http_auth and not origin:
            logger.warning(
                "HTTP auth not applied: no web origin in target URL %r",
                strip_url_credentials(str(http_auth.get("target_url", ""))),
            )
            http_auth = None

        context = await self._browser.new_context(
            viewport=self.viewport,
            user_agent=BROWSER_USER_AGENT,
            storage_state=storage_state,
            # Auto-grant permissions to prevent prompts from blocking automation
            permissions=AUTO_GRANT_PERMISSIONS,
            # Bypass HTTPS/certificate errors (self-signed certs, expired certs, etc.)
            # Controlled by IGNORE_HTTPS_ERRORS config flag (default: false)
            ignore_https_errors=IGNORE_HTTPS_ERRORS,
            # HTTP Basic Auth — Playwright handles 401 challenges at the protocol
            # level, before route handlers fire. This is required for the initial
            # navigation; route interception alone misses it.
            http_credentials=(
                {"username": http_auth["username"], "password": http_auth["password"],
                 "origin": origin}
                if http_auth else None
            ),
        )

        if http_auth:
            # Also send the header proactively (no 401 round-trip on
            # subrequests), scoped to the same origin
            try:
                await self.apply_http_auth(
                    context, http_auth["username"], http_auth["password"], origin
                )
            except BaseException:
                await context.close()
                raise

        # Bound element-action waits so a stale ref or covered element fails
        # fast instead of eating Playwright's 30s default. Navigation keeps
        # the 30s default (set explicitly, since set_default_timeout would
        # otherwise also shrink go_back/go_forward/goto waits).
        context.set_default_timeout(DEFAULT_ACTION_TIMEOUT_MS)
        context.set_default_navigation_timeout(DEFAULT_NAVIGATION_TIMEOUT_MS)

        return context

    async def snapshot_storage_state(self, context: BrowserContext) -> dict:
        """
        Capture the current storage state of a browser context.

        This includes cookies, localStorage, and sessionStorage.
        Used for creating checkpoints at branch points.

        Args:
            context: The browser context to snapshot

        Returns:
            Storage state dict that can be passed to create_isolated_context()
        """
        return await context.storage_state()

    @property
    def browser(self) -> Optional[Browser]:
        """Get the browser instance."""
        return self._browser

    async def apply_http_auth(
        self,
        context: BrowserContext,
        username: str,
        password: str,
        target_url: str,
    ) -> None:
        """
        Apply HTTP Basic Auth credentials to a browser context.

        Uses route interception to add Authorization header to requests
        matching the target domain. This prevents credential leakage to
        third-party resources.

        Args:
            context: The browser context to apply auth to
            username: HTTP Basic Auth username
            password: HTTP Basic Auth password
            target_url: The URL requiring auth (credentials scoped to this domain)
        """
        # Encode credentials as base64
        credentials = f"{username}:{password}"
        encoded = base64.b64encode(credentials.encode()).decode()
        auth_header = f"Basic {encoded}"

        # Match the target's origin only (scheme://host[:port]/**, as the
        # browser writes request URLs: no userinfo, no default port) to
        # avoid credential leakage to third parties
        route_pattern = f"{url_origin(target_url)}/**"

        logger.debug(f"Applying HTTP auth to route pattern: {route_pattern}")

        async def add_auth_header(route):
            """Route handler that adds Authorization header to matching requests."""
            headers = {**route.request.headers, "Authorization": auth_header}
            await route.continue_(headers=headers)

        # Apply only to requests matching the target domain
        await context.route(route_pattern, add_auth_header)
