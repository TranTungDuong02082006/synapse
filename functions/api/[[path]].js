const liveRoot = "/api/v1/analysis";
const capabilities = `${liveRoot}/capabilities`;
const liveSessionRoute = /^\/api\/v1\/analysis\/[a-f0-9]{32}\/(?:trace|explain)$/;
const liveCircuitRoute = /^\/api\/v1\/analysis\/[a-f0-9]{32}\/circuit$/;

function origin(value) {
  try {
    const url = new URL(value);
    if (url.protocol === "https:" && url.origin === value.replace(/\/$/, "")) {
      return url.origin;
    }
  } catch {
    return null;
  }
  return null;
}

function proxy(request, incoming, upstream, headers) {
  const target = new URL(upstream);
  target.pathname = incoming.pathname;
  target.search = incoming.search;
  return fetch(target, {
    method: request.method,
    headers,
    body: request.method === "POST" ? request.body : undefined,
    redirect: "manual",
  });
}

export async function onRequest({ request, env }) {
  const incoming = new URL(request.url);
  const path = incoming.pathname;
  const read = request.method === "GET" || request.method === "HEAD";
  const liveRead = path === capabilities || liveCircuitRoute.test(path);
  const liveWrite = path === liveRoot || path === `${liveRoot}/chat`
    || path === `${liveRoot}/cancel` || liveSessionRoute.test(path);
  const liveRoute = (read && liveRead) || (request.method === "POST" && liveWrite);
  if (!read && !liveRoute) {
    return new Response("Method not allowed.", { status: 405, headers: { Allow: "GET, HEAD" } });
  }

  if (liveRoute) {
    const live = origin(env.SYNAPSE_LIVE_ORIGIN);
    const headers = new Headers({ Accept: "application/json" });
    if (env.SYNAPSE_MODAL_KEY && env.SYNAPSE_MODAL_SECRET) {
      headers.set("Modal-Key", env.SYNAPSE_MODAL_KEY);
      headers.set("Modal-Secret", env.SYNAPSE_MODAL_SECRET);
    } else if (!env.SYNAPSE_MODAL_KEY && !env.SYNAPSE_MODAL_SECRET && env.SYNAPSE_DEMO_SECRET) {
      headers.set("X-Synapse-Demo-Secret", env.SYNAPSE_DEMO_SECRET);
    }

    if (live && (headers.has("Modal-Key") || headers.has("X-Synapse-Demo-Secret"))) {
      for (const name of ["Content-Type", "X-Synapse-Chat"]) {
        const value = request.headers.get(name);
        if (value) headers.set(name, value);
      }
      try {
        const upstream = await proxy(request, incoming, live, headers);
        if (path !== capabilities || upstream.ok) return upstream;
      } catch {
        if (path !== capabilities) {
          return new Response("Gemma worker is unavailable.", { status: 502 });
        }
      }
    }
    if (path !== capabilities) {
      return new Response("Gemma worker is offline.", { status: 503 });
    }
  }

  const recorded = origin(env.SYNAPSE_API_ORIGIN);
  if (!recorded) return new Response("Synapse API origin is not configured.", { status: 503 });
  try {
    return await proxy(request, incoming, recorded, { Accept: "application/json" });
  } catch {
    return new Response("Synapse backend is unavailable.", { status: 502 });
  }
}
