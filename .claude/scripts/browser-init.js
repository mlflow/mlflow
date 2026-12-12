// Init script for agent-browser sessions: pass it with --init-script on the
// `open` that starts the session.

// Report the browser as online. The sandbox has no network interface other than
// loopback, so Chromium sets navigator.onLine to false, and React Query then pauses requests
// that change data.
Object.defineProperty(Navigator.prototype, "onLine", { get: () => true, configurable: true });

const URL_BAR_HEIGHT = 40;

// Defines caption(text, theme, position) for videos: shows text in a bar at the top or bottom
// of the page; caption() hides it.
// Pass theme "dark" on dark pages to use a light caption.
window.caption = (text, theme = "light", position = "top") => {
  let el = document.getElementById("browser-caption");
  if (!el) {
    el = document.createElement("div");
    el.id = "browser-caption";
    el.style.cssText =
      "position:fixed;left:50%;transform:translateX(-50%);z-index:2147483647;" +
      "padding:10px 20px;border-radius:8px;backdrop-filter:blur(6px);" +
      "border:1px solid;box-shadow:0 4px 16px rgba(0,0,0,.4);" +
      "font:600 20px/1.3 system-ui,sans-serif;pointer-events:none;width:max-content;max-width:90vw;text-align:center";
    document.documentElement.appendChild(el);
  }
  const dark = theme === "dark";
  el.style.top = position === "bottom" ? "" : `${URL_BAR_HEIGHT + 32}px`;
  el.style.bottom = position === "bottom" ? "32px" : "";
  el.style.background = dark ? "rgba(255,255,255,.85)" : "rgba(0,0,0,.6)";
  el.style.color = dark ? "#111" : "#fff";
  el.style.borderColor = dark ? "rgba(0,0,0,.2)" : "rgba(255,255,255,.4)";
  el.textContent = text || "";
  el.style.display = text ? "" : "none";
};

// Draws a fake dark URL bar at the top of the page, because recordings and screenshots show only
// the viewport and not the browser's own address bar. Only the top frame gets one.
if (window.top === window) {
  const icon = (d) =>
    `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" ` +
    `stroke-width="2" stroke-linecap="round" stroke-linejoin="round" ` +
    `style="flex:none;box-sizing:content-box;padding:5px;border-radius:50%"><path d="${d}"/></svg>`;
  const bar = document.createElement("div");
  bar.id = "browser-url-bar";
  bar.style.cssText =
    `position:fixed;top:0;left:0;right:0;height:${URL_BAR_HEIGHT}px;z-index:2147483647;` +
    "box-sizing:border-box;display:flex;align-items:center;gap:4px;padding:0 9px;" +
    "background:#35363a;border-bottom:1px solid #202124;color:#9aa0a6;" +
    "font:400 14px/1 system-ui,sans-serif;pointer-events:none";
  // The padding moves the page below the bar. Elements with position:fixed do not move: one
  // at the top of the viewport (a drawer's header) is hidden behind the bar. A transform on
  // <body> would move them too, but it shifts every floating-ui popover by the bar's height.
  bar.innerHTML =
    `<style>html{box-sizing:border-box!important;padding-top:${URL_BAR_HEIGHT}px!important}</style>` +
    icon("M19 12H5m6-6l-6 6 6 6") +
    icon("M5 12h14m-6-6l6 6-6 6") +
    icon("M20 12a8 8 0 1 1-2.3-5.7M20 4v5h-5") +
    '<div style="flex:1;min-width:0;height:28px;box-sizing:border-box;margin-left:5px;padding:0 14px;' +
    "border-radius:14px;background:#202124;display:flex;align-items:center;" +
    'white-space:nowrap;overflow:hidden"><span style="color:#e8eaed"></span><span></span></div>';
  const [host, rest] = bar.querySelectorAll("span");
  const render = () => {
    host.textContent = location.host || location.href;
    rest.textContent = location.host ? location.pathname + location.search + location.hash : "";
  };
  render();
  const [back, forward, reload] = bar.querySelectorAll("svg");
  // Lights up the button that matches a back, forward or reload navigation, as if it was
  // clicked. The script cannot see a navigation start, so the button lights up on arrival.
  const flash = (type, from) => {
    const traversed = from && from.index < navigation.currentEntry.index ? forward : back;
    const button = type === "reload" ? reload : type === "traverse" ? traversed : null;
    // Chrome's own pressed state: a faint circle behind a white icon.
    const pressed = { background: "rgba(255,255,255,.2)", color: "#fff" };
    button?.animate([pressed, { ...pressed, offset: 0.5 }, {}], { duration: 600 });
  };
  // Fires on every same-document URL change: pushState, replaceState, hash changes, back/forward.
  window.navigation?.addEventListener("currententrychange", (event) => {
    render();
    flash(event.navigationType, event.from);
  });
  // The script runs before the parser creates <html>, so wait for it.
  const mount = () => document.documentElement?.appendChild(bar);
  if (!mount()) {
    new MutationObserver((_, observer) => mount() && observer.disconnect()).observe(document, {
      childList: true,
    });
  }
  // A reload or a back/forward that loads a new document runs this script again, so light up
  // the button from how this document was reached. Wait for a frame so the flash is painted.
  const flashActivation = () => {
    const activation = window.navigation?.activation;
    requestAnimationFrame(() => flash(activation?.navigationType, activation?.from));
  };
  flashActivation();
  // A back/forward that restores this document from the back/forward cache does not run this
  // script again and does not fire currententrychange.
  window.addEventListener("pageshow", (event) => event.persisted && flashActivation());
}
