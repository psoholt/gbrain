/**
 * Fact keys a person merged (`gbrain facts merge-entity`, core/facts/entity-merge.ts). A name with no page keys its facts
 * under its own slug, so two spellings of one person make two keys. The merge records `old -> surviving` in slug_aliases
 * under its own note, and entity resolution follows only those rows: a rename alias keeps its meaning, and a
 * resemblance between two names never merges them.
 */
import type { BrainEngine } from '../engine.ts';
import { rethrowCapabilityRefusal } from '../engine-capability-refusal.ts';
import { isMissingSchemaObject } from '../utils.ts';

export const ENTITY_MERGE_NOTE = 'entity_merge';

/** The key `slug` was merged into, or null. Merges repoint earlier ones, so one read reaches the last key. */
export async function mergedEntityKey(engine: Pick<BrainEngine, 'executeRaw'>, sourceId: string, slug: string | null): Promise<string | null> {
  if (!slug) return null;
  try {
    const [row] = await engine.executeRaw<{ canonical_slug: string }>(
      'SELECT canonical_slug FROM slug_aliases WHERE source_id = $1 AND alias_slug = $2 AND notes = $3', [sourceId, slug, ENTITY_MERGE_NOTE]);
    return row?.canonical_slug ?? null;
  } catch (error) {
    rethrowCapabilityRefusal(error);
    if (isMissingSchemaObject(error, 'table', 'slug_aliases')) return null;
    throw error;
  }
}
