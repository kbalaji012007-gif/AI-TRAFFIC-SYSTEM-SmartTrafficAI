/* Backend WebSocket endpoint configuration for cross-origin static hosting (e.g., Vercel).
 * Uses same-origin automatically on localhost, LAN IPs, and *.onrender.com.
 */
(function () {
  const RENDER_WS_BASE = "wss://ai-traffic-system-smarttrafficai.onrender.com";
  const host = window.location.hostname;
  const isLocalOrRender =
    host === "localhost" ||
    host === "127.0.0.1" ||
    host.endsWith(".onrender.com") ||
    /^10\./.test(host) ||
    /^192\.168\./.test(host) ||
    /^172\.(1[6-9]|2\d|3[0-1])\./.test(host);

  const sameOriginProto = window.location.protocol === "https:" ? "wss" : "ws";
  window.SmartTrafficConfig = {
    wsBase: isLocalOrRender ? `${sameOriginProto}://${window.location.host}` : RENDER_WS_BASE,
  };
})();
