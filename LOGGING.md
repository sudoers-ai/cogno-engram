# Logging — convenção desta lib

Esta biblioteca **emite** logs; o **host configura** (handlers, formato, nível,
contexto de tenant). Regras:

1. Use `logging.getLogger(__name__)` no topo do módulo. Nada de handlers,
   formatters, `basicConfig` ou um `get_logger` próprio.
2. Mensagem = só o fato de domínio, em `key=value`, sempre lazy:
   `logger.info("tier=2 event=consolidation_done extracted=%d", n)`.
   NÃO coloque tenant_id / timestamp / channel na mensagem — o host injeta
   via contextvars + Filter no root logger (carimbado em todo LogRecord).
3. Níveis:
   - **ERROR**  → nunca aqui; erro fatal vira exceção e propaga (host loga ERROR).
   - **WARNING**→ condição recuperada/tratada (fallback, parse coercion, verify falho).
   - **INFO**   → marco caro e raro; NÃO happy-path por request.
   - **DEBUG**  → trace de diagnóstico (contagens, ids, scores). DEV-ONLY,
                  jamais ligado em produção multi-tenant. Nunca prompt, resposta
                  crua ou transcrição: a regra abaixo vale em todos os níveis.
4. Controle de nível é por pacote: `logging.getLogger("cogno_engram").setLevel(...)`.

O host anexa o handler (TenantFilter + JsonFormatter) ao root logger real;
veja `cogno/core/logging.py` no host como referência.

## Nota específica do cogno-engram

- **WARNING** em JSON inválido da LLM de consolidação (`_parse_memories`) e da
  extração de relações do Knowledge Graph (degradação tratada, não fatal).
- **WARNING** quando a `edge_rule` do host falha numa relação (`event=edge_rule_failed`): só o
  tipo do erro, nunca os rótulos. A relação não é gravada.
- **No line carries text somebody else wrote.** A scope is logged as `scope_sha`
  (`write_loss.scope_digest`: the same conversation gives the same twelve characters, and the digest
  has no key, so a phone number can be recovered from it by trying them all: it keeps the number out
  of the line in clear, and the log is still personal data), a node by
  its id, an error by its class (`error=ValueError`), never with a traceback: the message of an
  exception quotes the text it was raised on. No label, relation, message or document text, at any
  level. `tests/test_no_log_line_carries_third_party_text.py` reads every logging call and holds
  the short list of exceptions, each with its reason.
- **Documents** (`ingest`): `kb_text_withheld` (INFO, and only when something stayed out: `document=`,
  `version=` and `chars=`, how many characters). When the caller's `withhold` fails, the line is
  `kb_extract_failed` with `reason=internal`, and `detail=` has the class of its error or a count of
  pages: its message may quote the text.
- **Write losses** (`write_loss`): `turn_discarded_conflict`, `turn_allocation_exhausted` and
  `trace_overwrite_refused` are an **ERROR**, an exception to rule 3: the turn goes on, and a row of
  it was not written. The fields are `scope_sha`, `session_sha` (the same digest, taken of the
  session id, which the host composes and which can hold a phone number), `turn=` and `reason=`. An
  observer registered with `subscribe` receives those same fields.
- **WARNING** when `ensure_schema` could not drop an index the schema no longer has
  (`event=retired_index_kept`, with the class of the error): the lock did not come in time, or the
  database refused the drop for another reason. The start went on, and the next one tries again.
- **Schema probe** (`schema_probe`): `graph_schema_ok|absent|unverified|stale`, and the same four for
  `documents_schema_*`, `cards_schema_*` and `store_schema_*`, with `stage=` and, when a re-ask changed the answer,
  `previous=`. `schema_check_skipped` (WARNING) when a stale store was started anyway. **`stale` is
  an ERROR**, an exception to rule 3: the process goes on, and every turn is worse until somebody
  migrates. `reason=` quotes the SERVER, about this library's own statements over a
  scope that holds nothing, and only the server: an error raised before it answered is named by its
  class, with or without the caller's `redact`, and a text that looks like a connection string by its
  class and SQLSTATE.
- **Retention** (`retention`): `memory_retention_started` (INFO: mode, window, ceiling),
  `memory_retention_scopes` and `memory_retention_swept` (INFO, on every pass and at zero too, which is
  the exception to rule 3's INFO: a rule of months that is silent cannot be told from one that never
  ran), `memory_retention_capped` (WARNING: `cap=`, `acted=` and `left=`, the rows the rule catches that
  wait for the next pass), `memory_retention_failed` (WARNING, and **ERROR from the
  third failed pass in a row**: the loop goes on, and nothing is being deleted). Scopes are counted,
  never listed. The caller's `error_class` names the exception, and a companion's `name` and `rule`
  are the caller's words: a class and constants, never text somebody wrote.
- **Purge marks** (`tombstones`): `purge_guard_unarmed` (WARNING, once per process and path: a writer
  asked with no instant to ask from), `write_withheld_after_purge` (WARNING: the path, `scope_sha`, and
  the tenant when the caller's `tenant_of` names one), `purge_mark_read_failed` (WARNING, unless the
  caller's `on_unavailable` took it), `purge_tombstone_sweep_started` and `purge_tombstones_swept`
  (INFO), `purge_tombstone_sweep_failed` and `housekeeping_rider_failed` (WARNING),
  `housekeeping_rider_swept` (INFO). A path outside the caller's closed set is written as `unknown`.
- **What a memory was made of** (`origins`): `origin_not_linked` (WARNING, once per pass: the memory was saved and has no
  link, and neither will the others of the pass; `scope_sha`, and `reason=` is `no_id`, `no_message`, `other_scope`,
  `erased`, a word of `cards.REASONS` or the class of the error), and, from `hypnos`, `memories_linked` (INFO, once per
  pass that was handed an `Origins` and found something: `origin=`, `again=`, `known=` and `unlinked=`, how many of each).
- **Map upkeep** (`map_upkeep`): `graph_cleanup` (INFO: `mode=simulate|apply|undo`, `nodes=` and
  `edges=`) and `graph_cleanup_refused` (INFO: `mode=`, `reason=`), `graph_limit` (INFO, only for a
  company that lost something: `personas=`, `subjects=`, `nodes=`, `edges=`) and `graph_limit_failed`
  (WARNING: the company keeps everything and is tried again; `error=` is the class of the error, or the
  reason of the refusal), `graph_verdict` (INFO: `edge=` is the id of the row, `status=`, `changed=`) and
  `graph_verdict_refused` (INFO: `reason=`), `graph_upkeep_carrier_failed` (WARNING:
  `carrier=copy|trail|directory` and the class of the error; nothing was deleted), and
  `graph_edge_not_judged` (DEBUG: the relation did not enter). A reason is a word of
  `map_upkeep.REFUSALS`.
- **Portraits** (`portraits`): a line never says whose portrait it is, who asked for it, or a word of it.
  `portrait_gate_failed` (WARNING: `gate=role|quota|guard|pii|texts|rows|scope|holder`, what the caller
  brought raised, and `error=` is its class; the answer was then a «no»), `portrait_model_failed` (WARNING:
  `kind=relations|profile` and the class of the error, because the message of one may quote the prompt),
  `portrait_answer_refused` (WARNING: `kind=`, `attempt=`, which is 0 for a kept portrait that was refused to
  one more reader, `reason=` is a word of `portraits.ANSWER_REFUSALS`, and `detail=` is counts and the codes
  of the caller's own table of relations, never a word the model wrote), `portrait_usage_lost` (WARNING: the
  ledger failed, and the tokens were spent) and `portrait_forget_incomplete` (WARNING: `holders=`, `left=`,
  `removed=`; the erasure has to be asked again).
- **`retrieval` logs nothing.** `search_record` is one search as numbers and codes, and it is for the
  caller's trace, which has an access rule and a deadline. It is never a log line: a code is a digest a
  short id can be guessed from.
- **INFO** nos marcos caros e raros: consolidação Tier-2/Tier-3 concluída,
  pruning/re-embedding/poda de órfãos (contagens), and `event=retired_index_dropped`, once per
  index and database.
- **DEBUG** em ingestão de entidades NER no grafo e nos scores do reranker
  (Pass-1 sim/recency/category + cross-encoder Pass-2). A transcrição enviada ao
  modelo é conteúdo de usuário → nunca entra no log, em nível nenhum.
