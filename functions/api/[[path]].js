export async function onRequest({ request, env }) {
  if (!["GET", "HEAD"].includes(request.method)) {
    return new Response("This demo serves recorded cases.", {
      status: 405,
      headers: { Allow: "GET, HEAD" },
    });
  }

  let upstream;
  try {
    upstream = new URL(env.SYNAPSE_API_ORIGIN);
    if (upstream.protocol !== "https:" || upstream.username || upstream.password) {
      throw new Error("An HTTPS origin is required");
    }
  } catch {
    return new Response("Synapse API origin is not configured.", { status: 503 });
  }

  const incoming = new URL(request.url);
  upstream.pathname = incoming.pathname;
  upstream.search = incoming.search;

  try {
    return await fetch(upstream, {
      method: request.method,
      headers: { Accept: "application/json" },
      redirect: "manual",
    });
  } catch {
    return new Response("Synapse backend is unavailable.", { status: 502 });
  }
}
