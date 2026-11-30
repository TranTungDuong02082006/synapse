MATCH (dataset:Dataset {key:$dataset})-[:HAS_CASE]->(c:Conversation {case_id:$case})
MATCH (c)-[:HAS_TRACE]->(:TraceRun)-[:HAS_PATH]->(:PublishedPath {policy_key:$policy})
         -[:USES_FEATURE]->(f:Feature {feature_id:$feature})
MATCH (f)<-[:USES_FEATURE]-(:PublishedPath {policy_key:$policy})<-[:HAS_PATH]-(:TraceRun)
         <-[:HAS_TRACE]-(other:Conversation)<-[:HAS_CASE]-(dataset)
WHERE other.case_id <> $case
RETURN DISTINCT other.case_id AS case_id, other.title AS title, other.correct AS correct
ORDER BY case_id
