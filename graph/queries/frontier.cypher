UNWIND $keys AS key
MATCH (s:TraceNode {key:key})-[a:ATTR]->(d:TraceNode)
WHERE s.trace_key = $trace AND d.trace_key = $trace AND a.path_cost IS NOT NULL
RETURN s.key AS src, d.key AS dst, d.source_node_id AS local_id,
       d.traversable_outdegree AS degree, a.path_cost AS cost
