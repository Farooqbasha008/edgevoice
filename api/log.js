// Telemetry sink. The browser posts batches of events; each event becomes one log line
// in Vercel's runtime logs ("EV {...}"), which is where they are read for debugging.
// No storage, no database, nothing kept beyond Vercel's normal log retention.
export default async function handler(req, res) {
  if (req.method !== 'POST') return res.status(405).end();
  let body = req.body;
  try {
    if (typeof body === 'string') body = JSON.parse(body);
    if (!body || typeof body !== 'object') {
      const chunks = [];
      for await (const c of req) chunks.push(c);
      body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
    }
  } catch {
    return res.status(400).end();
  }
  const sid = String(body.sid || '?').slice(0, 16);
  const build = String(body.build || '?').slice(0, 12);
  const events = Array.isArray(body.events) ? body.events.slice(0, 200) : [];
  for (const ev of events) {
    const line = JSON.stringify({ sid, build, ...ev });
    console.log('EV ' + (line.length > 4000 ? line.slice(0, 4000) : line));
  }
  res.status(204).end();
}
