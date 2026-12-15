/**
 * `gbrain facts merge-entity`: two fact keys without a page that name one entity ("Alice" saved as `alice`, "Alice
 * Example" as `alice-example`) become one, because a person said so. Nothing here guesses that two names match.
 *
 * The rows move in place: `entity_slug` changes and the last-write attribution names the merge. Ids, dates, provenance,
 * creator, origin, trust tier (withTrustKeep: the mover is not the author) and embeddings stay, and no row is deleted or
 * expired. Exact duplicates across the two keys are reported and kept (recall shows one). The
 * old key is recorded in slug_aliases (entities/merged-keys.ts), and remember and recall then read it as the surviving one.
 *
 * Refused: a key that has a page (its rename, redirect or alias is the page's own business) and a fact read from a page,
 * which the next extraction would write back under its old key. A managed brain's writer guard refuses the write itself.
 */
import type { BrainEngine } from '../engine.ts';
import { opError } from '../ops/contract.ts';
import { withUnmanagedBeliefs } from '../belief/projection-point.ts';
import { noteBelief } from '../belief/ledger.ts';
import { ENTITY_MERGE_NOTE, mergedEntityKey } from '../entities/merged-keys.ts';
import { maintenanceTransaction } from '../persistence/attribution.ts';
import { withTrustKeep } from '../persistence/context.ts';
import { MOVE_WITHDRAWAL_SUBJECT_SQL } from './withdrawal-schema.ts';

export interface EntityMergeOptions {
  sourceId: string;
  from: string;
  to: string;
  dryRun?: boolean;
  /** Called inside the transaction with every row of both keys as stored, before anything changes; a throw stops the merge. */
  backup?: (snapshot: EntityMergeSnapshot) => void;
}
export interface EntityMergeSnapshot {
  source_id: string; from: string; to: string;
  facts: Array<Record<string, unknown>>; fact_withdrawals: Array<Record<string, unknown>>; slug_aliases: Array<Record<string, unknown>>;
}
export interface EntityMergeReport {
  source_id: string; from: string; to: string; dry_run: boolean;
  moved: number; moved_ids: number[];
  before: { from: number; to: number };
  after: { from: number; to: number };
  /** Active facts with the same text under both keys, as [moved id, id already under the surviving key]; both are kept. */
  exact_duplicates: Array<[number, number]>;
}

const refuse = (message: string, fix: string) => opError('invalid_params', `merge-entity: ${message} Nothing was changed.`, fix);

async function plan(tx: BrainEngine, { sourceId, from, to }: EntityMergeOptions): Promise<{ snapshot: EntityMergeSnapshot; report: EntityMergeReport }> {
  if (from === to) throw refuse(`"${from}" and "${to}" are the same key.`, 'Name two different keys, as recall prints them in entity_slug.');
  const mergedTo = await mergedEntityKey(tx, sourceId, to);
  if (mergedTo) throw refuse(`"${to}" was already merged into "${mergedTo}".`, `Merge into "${mergedTo}" instead.`);
  const pages = await tx.executeRaw<{ slug: string }>('SELECT slug FROM pages WHERE source_id = $1 AND slug = ANY($2::text[])', [sourceId, [from, to]]);
  if (pages.length) throw refuse(`"${pages[0]!.slug}" has a page.`, 'Give the page an alias for the other name, or redirect one page to the other, instead.');
  const read = (table: string, where: string) => tx.executeRaw<{ row: Record<string, unknown> }>(
    `SELECT to_jsonb(t) AS row FROM ${table} t WHERE t.source_id = $1 AND ${where}`, [sourceId, [from, to]]).then(rows => rows.map(r => r.row));
  const facts = await read('facts', 't.entity_slug = ANY($2::text[]) ORDER BY t.id FOR UPDATE');
  const snapshot: EntityMergeSnapshot = { source_id: sourceId, from, to, facts,
    fact_withdrawals: await read('fact_withdrawals', 't.subject = ANY($2::text[])'),
    slug_aliases: await read('slug_aliases', '(t.alias_slug = ANY($2::text[]) OR t.canonical_slug = ANY($2::text[]))') };
  const moving = facts.filter(f => f.entity_slug === from);
  const staying = facts.filter(f => f.entity_slug === to);
  for (const [key, rows] of [[from, moving], [to, staying]] as const) {
    if (!rows.length) throw refuse(`no fact in source ${sourceId} is saved under "${key}".`, 'Pass keys as recall prints them in entity_slug.');
  }
  const paged = moving.find(f => f.source_markdown_slug != null || f.dimension != null);
  if (paged) throw refuse(`fact ${paged.id} was read from a page${paged.source_markdown_slug ? ` (${paged.source_markdown_slug})` : ''}.`, 'Correct the name on that page; its facts follow the page.');
  const duplicates = moving.filter(f => f.expired_at == null).flatMap(f => staying
    .filter(k => k.expired_at == null && k.fact === f.fact).map((k): [number, number] => [Number(f.id), Number(k.id)]));
  return { snapshot, report: { source_id: sourceId, from, to, dry_run: true, moved: moving.length, moved_ids: moving.map(f => Number(f.id)),
    before: { from: moving.length, to: staying.length }, after: { from: 0, to: moving.length + staying.length }, exact_duplicates: duplicates } };
}

export async function mergeFactEntity(engine: BrainEngine, opts: EntityMergeOptions): Promise<EntityMergeReport> {
  const { sourceId, from, to } = opts;
  if (opts.dryRun) return (await engine.transaction(tx => plan(tx, opts))).report;
  return withUnmanagedBeliefs(engine, sourceId, [from, to], 'facts_merge_entity', run => maintenanceTransaction(engine, tx => run(tx, async () => {
    const { snapshot, report } = await plan(tx, opts);
    opts.backup?.(snapshot);
    await tx.executeRaw(MOVE_WITHDRAWAL_SUBJECT_SQL, [sourceId, from, to]);
    const moved = await withTrustKeep(tx, ['facts'], () => tx.executeRaw<{ id: number }>(
      'UPDATE facts SET entity_slug = $3 WHERE source_id = $1 AND entity_slug = $2 RETURNING id', [sourceId, from, to]));
    const ids = moved.map(r => Number(r.id)).sort((a, b) => a - b);
    if (ids.join() !== report.moved_ids.join()) throw opError('revision_conflict', `merge-entity: facts under "${from}" changed during the merge. Nothing was changed.`, 'Run the preview again, then merge.');
    noteBelief({ kind: 'transferred', fromSlug: from, table: 'facts', ids });
    await tx.executeRaw('UPDATE slug_aliases SET canonical_slug = $3 WHERE source_id = $1 AND canonical_slug = $2 AND notes = $4', [sourceId, from, to, ENTITY_MERGE_NOTE]);
    await tx.executeRaw(`INSERT INTO slug_aliases (source_id, alias_slug, canonical_slug, notes) VALUES ($1, $2, $3, $4)
      ON CONFLICT (source_id, alias_slug) DO UPDATE SET canonical_slug = EXCLUDED.canonical_slug, notes = EXCLUDED.notes`, [sourceId, from, to, ENTITY_MERGE_NOTE]);
    return { ...report, dry_run: false };
  })));
}
