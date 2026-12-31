/* Shared offline-ready WebSocket client with automatic exponential backoff reconnection */

(function () {
  function setConnIndicator(state, text) {
    const dot = document.getElementById("ws-dot");
    const label = document.getElementById("ws-label");
    if (!dot || !label) return;
    dot.className = "dot " + state;
    label.textContent = text;
  }

  function connectStatusSocket(role, onData) {
    let retryMs = 1000;
    const maxRetryMs = 10000;
    let closedByUser = false;
    let ws = null;

    function open() {
      if (closedByUser) return;
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      const wsBase =
        (window.SmartTrafficConfig && window.SmartTrafficConfig.wsBase) ||
        `${proto}://${window.location.host}`;
      const url = `${wsBase}/ws/status?role=${encodeURIComponent(role)}`;
      setConnIndicator("warn", "Connecting...");

      ws = new WebSocket(url);

      ws.onopen = () => {
        retryMs = 1000;
        setConnIndicator("ok", "Live Connected");
      };

      ws.onmessage = (evt) => {
        try {
          const data = JSON.parse(evt.data);
          onData(data);
        } catch (err) {
          console.error("Failed to parse status payload", err);
        }
      };

      ws.onclose = () => {
        if (closedByUser) return;
        setConnIndicator("err", `Disconnected (retrying in ${Math.round(retryMs / 1000)}s)`);
        setTimeout(open, retryMs);
        retryMs = Math.min(retryMs * 2, maxRetryMs);
      };

      ws.onerror = () => {
        try { ws.close(); } catch (_) {}
      };
    }

    open();
    return () => {
      closedByUser = true;
      if (ws) ws.close();
    };
  }

  function signalColorFromPhase(phaseName) {
    if (!phaseName) return "none";
    if (phaseName === "ALL_RED") return "red";
    if (phaseName.includes("YELLOW")) return "yellow";
    if (phaseName.includes("EW_GREEN")) return "green";
    if (phaseName.includes("NS_GREEN")) return "red"; // Red for EW arterial
    return "none";
  }

  function modeBadgeClass(mode) {
    if (mode === "EMERGENCY_PRIORITY") return "emergency";
    if (mode === "PREEMPT_REQUESTED" || mode === "RECOVERY") return "warn";
    return "active";
  }

  window.SmartTrafficUI = {
    connectStatusSocket,
    signalColorFromPhase,
    modeBadgeClass,
  };
})();
