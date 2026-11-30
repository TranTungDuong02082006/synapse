const quote = (text) => `“${text}”`;

export function traceNodeName(node) {
  const phrase = node.anchor?.phrase?.trim();
  const piece = node.token_text?.trim();
  if (node.kind === "logit") return piece ? `Answer ${quote(piece)}` : "Selected reply";
  if (node.kind === "embedding") {
    if (piece) return quote(piece);
    return phrase ? `Text from ${quote(phrase)}` : "Prompt marker";
  }
  const name = node.kind === "error" ? "Unexplained signal" : "Internal signal";
  return phrase ? `${name} near ${quote(phrase)}` : `${name} near the reply`;
}

function sourceName(node) {
  if (node.kind !== "embedding") return traceNodeName(node).replace(/^./, (letter) => letter.toLowerCase());
  const phrase = node.anchor?.phrase?.trim();
  const piece = node.token_text?.trim();
  if (piece && node.reply_prefix) return `${quote(piece)} from the reply so far`;
  if (piece && phrase && piece !== phrase) return `${quote(piece)} in ${quote(phrase)}`;
  return piece ? quote(piece) : phrase ? `text from ${quote(phrase)}` : "prompt marker";
}

export function traceRelationship(source, target, weight) {
  const positive = weight > 0;
  const name = sourceName(source);
  const subject = name.startsWith("“") ? name : `The ${name}`;
  if (target.kind === "logit") {
    const answer = target.token_text?.trim();
    const destination = answer ? `the score for ${quote(answer)}` : "the selected reply’s score";
    return `${subject} ${positive ? "raises" : "lowers"} ${destination} in this trace.`;
  }
  const destination = source.kind === target.kind && traceNodeName(source) === traceNodeName(target)
    ? "another signal at the same phrase" : `the ${sourceName(target)}`;
  return `${subject} ${positive ? "adds to" : "subtracts from"} ${destination} in this trace.`;
}

export function describeTraceNode(node, incoming, outgoing) {
  const name = sourceName(node);
  const directAnswer = outgoing.find(({ target }) => target.kind === "logit");
  let text;
  if (node.kind === "embedding") {
    text = node.reply_prefix ? `${name} was already in the assistant’s reply when the model scored the selected continuation.`
      : node.anchor ? `The model read ${name} as part of the conversation.`
        : "This input marks the structure of the prompt, such as a message boundary.";
  } else if (node.kind === "logit") {
    const answer = node.token_text?.trim();
    text = `This is the model’s score for ${answer ? quote(answer) : "the selected reply"} at the position being analyzed.`;
  } else if (node.kind === "error") {
    text = "Part of the model’s activity here could not be reconstructed from its identified features. This node tracks that remaining signal.";
  } else {
    text = node.anchor?.phrase ? `This internal signal was active near ${quote(node.anchor.phrase.trim())}.`
      : "This internal signal was active around the reply.";
    text += " Its meaning has not been verified.";
  }
  const inputs = incoming.filter(({ source }) => source.kind === "embedding");
  const sources = inputs.length ? inputs : incoming;
  const shown = [sources.find(({ weight }) => weight > 0), sources.find(({ weight }) => weight < 0)];
  const links = [...new Set([...shown, directAnswer ?? outgoing[0]].filter(Boolean))];
  return { text, relationships: links.map(({ source, target, weight }) => traceRelationship(source, target, weight)) };
}

export function traceTechnicalDetails(item) {
  if (item.kind === "edge") return [
    `Source node: ${item.source.graph_node_id ?? item.source.id}`,
    `Target node: ${item.target.graph_node_id ?? item.target.id}`,
    `Local contribution weight: ${item.weight > 0 ? "+" : ""}${item.weight.toPrecision(6)}`,
  ];
  const fields = [
    ["Node ID", item.graph_node_id ?? item.id], ["Position", item.position], ["Vocabulary ID", item.token_id],
    ["Feature index", item.feature_index], ["Feature ID", item.feature_id], ["Layer", item.layer],
    ["Incoming links", item.incoming_count], ["Outgoing links", item.outgoing_count],
  ];
  return fields.filter(([, value]) => value != null).map(([label, value]) => `${label}: ${value}`);
}
