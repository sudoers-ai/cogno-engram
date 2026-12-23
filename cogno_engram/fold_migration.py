"""Fundir os nós que a identidade nova faz colidir — com o operador ao volante.

`cogno_engram/folding.py` passou a identidade de nó a ignorar caixa E acento: `José` e `Jose`
são a mesma pessoa. Numa base que já corria, isso significa que linhas hoje DISTINTAS passam a
ser a mesma — e a UNIQUE nova recusa-se a nascer enquanto elas existirem, de propósito.

**Porque é que o `ensure_schema` não funde sozinho, e porque é que isto existe na mesma.** Fundir
automaticamente escolheria um dos rótulos e mudaria as arestas do outro de dono, em silêncio, num
grafo cujo propósito é dizer factos sobre pessoas. Mas parar aí deixa o operador com um traceback
e um `psql` — e no cluster de outra pessoa isso é pior do que a fusão automática, porque o SQL que
ele vai escrever à pressa é exactamente o SQL perigoso que este módulo evita. A resposta certa não
é "não fundir", é **"fundir com o operador ao volante"**: um relatório que se lê antes, e uma
aplicação que exige `dry_run=False` escrito à mão.

**O perigo concreto, medido e não imaginado.** Em Postgres as arestas referenciam
`source_id`/`target_id` com `ON DELETE CASCADE`. Um `DELETE` do nó duplicado — o comando óbvio,
o que qualquer um escreveria — **leva as arestas dele consigo, sem aviso**. Fundir é portanto
REPONTAR primeiro e apagar depois, nunca o contrário.

**Não passa pela porta `KnowledgeGraph`, e não é preguiça.** A porta endereça nós por RÓTULO, e
depois da dobragem `delete_node(scope, "Jose")` casa com as DUAS linhas em conflito — a porta
deixou de as saber distinguir, que é precisamente a condição que este módulo existe para
resolver. Só `id` as separa, e `id` é do adaptador.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field

from cogno_engram.folding import SQUEEZE_LABEL_SQL
from cogno_engram.types import NODE_TYPES_KEPT_APART, reuse_stored_node


@dataclass
class CollidingNode:
    """Uma das linhas que a identidade nova funde."""

    id: int
    label: str
    degree: int                       # quantas arestas lhe tocam — o critério de sobrevivência
    attributes: dict = field(default_factory=dict)
    node_type: str = ""               # the type STORED on this row


@dataclass
class Collision:
    """Um grupo `(scope, node_type)` cujos rótulos dobram para a mesma chave.

    With ``across_types`` the rows may carry different types; ``node_type`` is then the type the
    survivor ENDS with, and each row's own type is in ``CollidingNode.node_type``."""

    scope: str
    node_type: str
    folded: str
    nodes: "list[CollidingNode]"
    #: ``across_types`` only: some row with this label is a PERSON or an ANIMAL, in this group or
    #: beside it. The merge leaves such a label alone unless told otherwise.
    needs_review: bool = False

    @property
    def survivor(self) -> CollidingNode:
        """O mais conectado; empate desfeito pelo `id` mais BAIXO — o mais antigo.

        Determinístico de propósito: o operador lê o relatório e vê exactamente o que a aplicação
        vai fazer. Um critério que dependesse da ordem de leitura daria relatórios que não
        correspondem à aplicação, que é a única coisa pior do que não ter relatório."""
        return max(self.nodes, key=lambda n: (n.degree, -n.id))

    @property
    def losers(self) -> "list[CollidingNode]":
        s = self.survivor
        return [n for n in self.nodes if n.id != s.id]

    def __str__(self) -> str:
        s = self.survivor
        def facts(n: CollidingNode) -> str:
            kind = f", {n.node_type}" if n.node_type and n.node_type != self.node_type else ""
            return f"(id={n.id}, {n.degree} arestas{kind})"

        others = ", ".join(f"{n.label!r} {facts(n)}" for n in self.losers)
        return f"{self.scope} / {self.node_type}: fica {s.label!r} {facts(s)} <- {others}"


_COLLISIONS_SQL = """
WITH g AS (
    SELECT n.id, n.scope, n.node_type, n.label, n.attributes,
           engram_fold(n.label) AS dobrado,
           (SELECT count(*) FROM knowledge_edges e
             WHERE e.source_id = n.id OR e.target_id = n.id) AS grau
      FROM knowledge_nodes n
     WHERE (%(scope)s::text IS NULL OR n.scope = %(scope)s)
)
SELECT scope, node_type, dobrado,
       json_agg(json_build_object('id', id, 'label', label, 'grau', grau,
                                  'attributes', attributes) ORDER BY id) AS nos
  FROM g
 GROUP BY scope, node_type, dobrado
HAVING count(*) > 1
 ORDER BY scope, node_type, dobrado
"""


_SAME_LABEL_SQL = f"""
WITH g AS (
    SELECT n.id, n.scope, n.node_type, n.label, n.attributes,
           engram_fold({SQUEEZE_LABEL_SQL.format(col="n.label")}) AS dobrado,
           (SELECT count(*) FROM knowledge_edges e
             WHERE e.source_id = n.id OR e.target_id = n.id) AS grau
      FROM knowledge_nodes n
     WHERE (%(scope)s::text IS NULL OR n.scope = %(scope)s)
)
SELECT scope, NULL AS node_type, dobrado,
       json_agg(json_build_object('id', id, 'label', label, 'grau', grau, 'node_type', node_type,
                                  'attributes', attributes) ORDER BY id) AS nos
  FROM g
 GROUP BY scope, dobrado
HAVING count(*) > 1
 ORDER BY scope, dobrado
"""


def group_across_types(nodes: "list[CollidingNode]") -> "list[tuple[str, list[CollidingNode]]]":
    """Split the rows of ONE label (oldest first) into the nodes they should be.

    Replays the rows through ``types.reuse_stored_node`` in the order they were stored, so the
    result is what a store with ``one_node_per_label`` on from the start would hold. Returns
    ``(final type, rows)`` per node, single-row ones included."""
    groups: "list[tuple[str, list[CollidingNode]]]" = []
    for node in nodes:
        reuse = reuse_stored_node(node.node_type, [kind for kind, _ in groups])
        if reuse is None:
            groups.append((node.node_type, [node]))
        else:
            index, kind = reuse
            groups[index] = (kind, [*groups[index][1], node])
    return groups


async def fold_collisions(conn, *, scope: "str | None" = None,
                          across_types: bool = False) -> "list[Collision]":
    """O relatório — SÓ LEITURA, e é o que se lê antes de decidir seja o que for.

    Corre contra uma base que ainda NÃO tem a UNIQUE nova (se já a tem, não há colisões por
    construção). Requer a função `engram_fold`, que o `ensure_schema` cria antes dos índices.

    ``across_types=True`` reports the rows ``types.reuse_stored_node`` would have kept as ONE node
    (``OBJECT`` and ``CONCEPT``, say), labels that differ only in whitespace included. Those exist
    legally under the unique index, so this mode is meant for a base that already has it. A
    ``PERSON`` or an ``ANIMAL`` is grouped with a ``CONCEPT`` and with nothing else, and every
    group of a label that has one is marked ``needs_review``: which "Ana" the bare concept meant
    is a question for a person."""
    cur = await conn.execute(_SAME_LABEL_SQL if across_types else _COLLISIONS_SQL,
                             {"scope": scope})
    out: "list[Collision]" = []
    for row in await cur.fetchall():
        row_scope, node_kind, folded, nodes = (row[0], row[1], row[2], row[3])\
            if not isinstance(row, dict) else\
            (row["scope"], row["node_type"], row["dobrado"], row["nos"])
        found = [CollidingNode(n["id"], n["label"], n["grau"], n.get("attributes") or {},
                               n.get("node_type") or node_kind) for n in nodes]
        groups = group_across_types(found) if across_types else [(node_kind, found)]
        review = across_types and any(n.node_type in NODE_TYPES_KEPT_APART for n in found)
        out.extend(Collision(row_scope, kind, folded, members, needs_review=review)
                   for kind, members in groups if len(members) > 1)
    return out


@dataclass
class Merge:
    """O que uma fusão FEZ (ou faria, em dry-run) — em factos contáveis, não em prosa."""

    collision: Collision
    edges_repointed: int = 0
    duplicate_edges_removed: int = 0
    self_loops_removed: int = 0
    nodes_deleted: int = 0
    aliases: "list[str]" = field(default_factory=list)
    #: The group was reported and NOT merged (see ``merge_people_and_animals``), so every number
    #: above is 0. Count them with ``sum(m.report_only for m in merges)``.
    report_only: bool = False


async def merge_fold_collisions(conn, *, dry_run: bool = True,
                                scope: "str | None" = None,
                                across_types: bool = False,
                                merge_people_and_animals: bool = False) -> "list[Merge]":
    """Funde cada colisão no seu sobrevivente. **`dry_run=True` por omissão, e é lei.**

    O default seguro aqui é o oposto do habitual: uma ferramenta que apaga nós de um grafo tem de
    exigir que alguém escreva `dry_run=False`, porque o custo de correr sem querer é perder
    ligações que ninguém sabe que existiam.

    A ordem importa e está medida: REPONTAR as arestas do perdido para o sobrevivente, remover as
    que passariam a duplicar (`UNIQUE (source_id, target_id, relation)`) ou a apontar para si
    próprias, guardar o rótulo perdido como alias, e SÓ ENTÃO apagar a linha. Apagar primeiro
    levaria as arestas atrás por `ON DELETE CASCADE` — silenciosamente.

    Em `dry_run` os mesmos passos correm sobre uma cópia das arestas (`_EdgePlan`), não estimados:
    o relatório diz o que a aplicação fará, ou não serve para decidir.

    ``across_types=True`` merges the groups ``fold_collisions(across_types=True)`` reports. The
    survivor takes the group's type, the losers' attributes fill its gaps (``identity_id`` is never
    replaced), and a label becomes an alias only when its spelling differs. Each group is applied
    in one transaction. No label lock is taken, so run it while nothing else writes the graph.

    A label that names a ``PERSON`` or an ``ANIMAL`` is NOT merged in that mode: its groups come
    back with ``report_only=True``, in the dry run and in the real one, and their rows are not
    touched. ``merge_people_and_animals=True`` merges them too. Without ``across_types`` it has no
    effect: that mode merges one type at a time, people included, as it always did."""
    merges: "list[Merge]" = []
    collisions = await fold_collisions(conn, scope=scope, across_types=across_types)
    plan = await _load_edge_plan(conn, collisions) if dry_run and collisions else None
    for col in collisions:
        f = Merge(collision=col)
        survivor_id = col.survivor
        if col.needs_review and not merge_people_and_animals:
            f.report_only = True
            merges.append(f)
            continue
        async with (conn.transaction() if across_types and plan is None else nullcontext()):
            for loser in col.losers:
                if not across_types or loser.label != survivor_id.label:
                    f.aliases.append(loser.label)
                if plan is not None:
                    dup, loops, moved = plan.absorb(survivor_id.id, loser.id)
                else:
                    # (a) arestas do perdido que, repontadas, colidiriam com uma do sobrevivente
                    dup = await _delete_duplicates(conn, survivor_id.id, loser.id)
                    # (b) arestas entre os dois — repontadas virariam laço sobre si
                    loops = await _delete_self_loops(conn, survivor_id.id, loser.id)
                    # (c) o resto muda de dono
                    moved = await _repoint(conn, survivor_id.id, loser.id)
                    if across_types:
                        await _absorb_node(conn, survivor_id.id, loser.id)
                        for alias in loser.attributes.get("aliases") or []:
                            if alias != survivor_id.label:
                                await _store_alias(conn, survivor_id.id, alias)
                    if not across_types or loser.label != survivor_id.label:
                        await _store_alias(conn, survivor_id.id, loser.label)
                    await conn.execute("DELETE FROM knowledge_nodes WHERE id = %s", (loser.id,))
                f.duplicate_edges_removed += dup
                f.self_loops_removed += loops
                f.edges_repointed += moved
                f.nodes_deleted += 1
            if plan is None and survivor_id.node_type != col.node_type:
                # Last: until its loser is gone, the type may still be taken by that row.
                await conn.execute(
                    "UPDATE knowledge_nodes SET node_type = %s, updated_at = now() WHERE id = %s",
                    (col.node_type, survivor_id.id))
        merges.append(f)
    return merges


_DUPLICATES_SQL = """
    DELETE FROM knowledge_edges WHERE id IN (
        SELECT e.id FROM knowledge_edges e
         WHERE (e.source_id = %(perdido)s OR e.target_id = %(perdido)s)
           AND EXISTS (
               SELECT 1 FROM knowledge_edges o
                WHERE o.relation = e.relation
                  AND o.source_id = CASE WHEN e.source_id = %(perdido)s
                                         THEN %(vivo)s ELSE e.source_id END
                  AND o.target_id = CASE WHEN e.target_id = %(perdido)s
                                         THEN %(vivo)s ELSE e.target_id END
                  AND o.id <> e.id)) RETURNING id
"""


async def _delete_duplicates(conn, survivor_id: int, loser: int) -> int:
    """Arestas do perdido cuja versão repontada JÁ existe no sobrevivente.

    Sem isto o `UPDATE` rebenta na `UNIQUE (source_id, target_id, relation)` — e rebentar a meio
    de uma fusão deixa o grafo em estado misto, que é pior do que não ter começado."""
    cur = await conn.execute(_DUPLICATES_SQL, {"perdido": loser, "vivo": survivor_id})
    return len(await cur.fetchall())


async def _delete_self_loops(conn, survivor_id: int, loser: int) -> int:
    """Arestas ENTRE os dois nós: repontadas, ficariam a apontar para si próprias.

    Um `José --CASADO_COM--> Jose` é artefacto da duplicação, não facto sobre a pessoa."""
    cur = await conn.execute(
        "DELETE FROM knowledge_edges "
        " WHERE (source_id = %(perdido)s AND target_id = %(vivo)s) "
        "    OR (source_id = %(vivo)s AND target_id = %(perdido)s) RETURNING id",
        {"perdido": loser, "vivo": survivor_id})
    return len(await cur.fetchall())


async def _repoint(conn, survivor_id: int, loser: int) -> int:
    """O resto das arestas do perdido muda de dono."""
    cur = await conn.execute(
        "UPDATE knowledge_edges "
        "   SET source_id = CASE WHEN source_id = %(perdido)s THEN %(vivo)s ELSE source_id END, "
        "       target_id = CASE WHEN target_id = %(perdido)s THEN %(vivo)s ELSE target_id END "
        " WHERE source_id = %(perdido)s OR target_id = %(perdido)s RETURNING id",
        {"perdido": loser, "vivo": survivor_id})
    return len(await cur.fetchall())


class _EdgePlan:
    """The dry run: the three steps above, on a copy of the edges, in the same order.

    A copy that CHANGES as the plan advances, because the steps are not independent: an edge
    dropped as a duplicate is not repointed, and once one loser's edge has moved, the next loser's
    may duplicate it. Counting each step against the untouched table reports both wrong."""

    def __init__(self, edges: "dict[int, tuple[int, int, str]]") -> None:
        self.edges = dict(edges)                      # id -> (source_id, target_id, relation)

    def absorb(self, survivor: int, loser: int) -> "tuple[int, int, int]":
        """``(duplicates dropped, self-loops dropped, edges repointed)`` for one loser."""
        def moved(e: "tuple[int, int, str]") -> "tuple[int, int, str]":
            return (survivor if e[0] == loser else e[0], survivor if e[1] == loser else e[1], e[2])

        holders = {e: i for i, e in self.edges.items()}       # (source, target, relation) is UNIQUE
        mine = [i for i, e in self.edges.items() if loser in e[:2]]
        duplicates = [i for i in mine if holders.get(moved(self.edges[i]), i) != i]
        for i in duplicates:
            del self.edges[i]
        loops = [i for i, e in self.edges.items() if {e[0], e[1]} == {survivor, loser}]
        for i in loops:
            del self.edges[i]
        rest = [i for i, e in self.edges.items() if loser in e[:2]]
        for i in rest:
            self.edges[i] = moved(self.edges[i])
        return len(duplicates), len(loops), len(rest)


async def _load_edge_plan(conn, collisions: "list[Collision]") -> _EdgePlan:
    ids = [n.id for c in collisions for n in c.nodes]
    cur = await conn.execute(
        "SELECT id, source_id, target_id, relation FROM knowledge_edges "
        " WHERE source_id = ANY(%s) OR target_id = ANY(%s)", (ids, ids))
    rows = [tuple(r.values()) if isinstance(r, dict) else tuple(r) for r in await cur.fetchall()]
    return _EdgePlan({r[0]: (r[1], r[2], r[3]) for r in rows})


async def _absorb_node(conn, survivor_id: int, loser: int) -> None:
    """What the loser knew and the survivor did not: its attributes only fill gaps."""
    await conn.execute(
        "UPDATE knowledge_nodes s "
        "   SET attributes = (coalesce(l.attributes, '{}'::jsonb) - 'aliases') "
        "                    || coalesce(s.attributes, '{}'::jsonb), "
        "       embedding = COALESCE(s.embedding, l.embedding) "
        "  FROM knowledge_nodes l WHERE s.id = %s AND l.id = %s", (survivor_id, loser))


async def _store_alias(conn, survivor_id: int, loser: str) -> None:
    """O rótulo que desaparece fica no sobrevivente, em `attributes.aliases`.

    Perder a grafia é perder informação: `Heitor Lacerda` e `heitor lacerda` são a mesma pessoa, mas
    saber que ela já se escreveu das duas maneiras é um facto sobre ela — e é o que permite
    desfazer a fusão à mão se alguém decidir que foi errada."""
    await conn.execute(
        "UPDATE knowledge_nodes "
        "   SET attributes = jsonb_set(coalesce(attributes,'{}'::jsonb), '{aliases}', "
        "       (coalesce(attributes->'aliases','[]'::jsonb) || to_jsonb(%s::text)), true) "
        " WHERE id = %s AND NOT coalesce(attributes->'aliases','[]'::jsonb) @> to_jsonb(%s::text)",
        (loser, survivor_id, loser))
