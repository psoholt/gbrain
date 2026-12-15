/**
 * Two spellings of one person that has no page ("Alice" and "Alice Example") key their facts under two slugs. An explicit
 * merge moves the rows in place and records the old key, and remember and recall then resolve it to the surviving one.
 */
import { afterAll, beforeAll, beforeEach, describe, expect, test } from 'bun:test';
import { mkdtempSync, readFileSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { PGLiteEngine } from '../src/core/pglite-engine.ts';
import { operationsByName, type OperationContext } from '../src/core/operations.ts';
import { resolveEntitySlug, resolveEntitySlugWithSource } from '../src/core/entities/resolve.ts';
import { mergeFactEntity } from '../src/core/facts/entity-merge.ts';
import { runFactsCommand } from '../src/commands/facts.ts';
import { resetPgliteState } from './helpers/reset-pglite.ts';

let engine: PGLiteEngine;
let dir: string;
const ctx = () => ({ engine, config: { engine: 'pglite' }, logger: { info() {}, warn() {}, error() {}, debug() {} },
  dryRun: false, remote: false, sourceId: 'default' }) as unknown as OperationContext;
const remember = (fact: string, entity: string) => operationsByName.remember.handler(ctx(), { fact, entity, provenance: 'test chat', content_origin: 'user_said' }) as Promise<{ entity_slug?: string }>;
const recall = async (entity: string) => ((await operationsByName.recall.handler(ctx(), { entity })) as { facts: Array<{ fact: string }> }).facts.map(f => f.fact).sort();
const rows = () => engine.executeRaw<{ row: Record<string, unknown> }>(`SELECT to_jsonb(f) AS row FROM facts f ORDER BY id`).then(r => r.map(x => x.row));
const keys = async () => (await rows()).map(r => r.entity_slug);

beforeAll(async () => {
  engine = new PGLiteEngine();
  await engine.connect({});
  await engine.initSchema();
  dir = mkdtempSync(join(tmpdir(), 'gbrain-entity-merge-'));
});
afterAll(async () => { await engine.disconnect(); rmSync(dir, { recursive: true, force: true }); });
beforeEach(async () => { await resetPgliteState(engine); });

describe('merging two page-less fact keys', () => {
  beforeEach(async () => {
    await remember('Prefers short replies', 'Alice');
    await remember('Lives in Exampleville', 'Alice Example');
  });

  test('the split exists before a merge, and a name is never merged by resemblance', async () => {
    expect(await keys()).toEqual(['alice', 'alice-example']);
    expect(await recall('alice')).toEqual(['Prefers short replies']);
    expect(await resolveEntitySlug(engine, 'default', 'Alicé Example')).toBe('alice-example');
  });

  test('moves rows in place: only the key and the last-write attribution change', async () => {
    const before = await rows();
    const report = await mergeFactEntity(engine, { sourceId: 'default', from: 'alice', to: 'alice-example' });
    expect(report).toMatchObject({ dry_run: false, moved: 1, before: { from: 1, to: 1 }, after: { from: 0, to: 2 }, exact_duplicates: [] });
    const authored = (list: Array<Record<string, unknown>>) => list.map(({ entity_slug: _key, last_write_request_id: _request, last_written_at: _at, ...kept }) => kept);
    expect(await keys()).toEqual(['alice-example', 'alice-example']);
    expect(authored(await rows())).toEqual(authored(before));
    expect(before[0]).toMatchObject({ trust_tier: 'agent_written', write_origin: { channel: 'cli:remember', content_origin: 'user_said' } });
  });

  test('the old name reads and writes the surviving key afterwards', async () => {
    await mergeFactEntity(engine, { sourceId: 'default', from: 'alice', to: 'alice-example' });
    const both = ['Lives in Exampleville', 'Prefers short replies'];
    for (const name of ['alice', 'Alice', 'alice-example', 'Alice Example']) expect(await recall(name)).toEqual(both);
    await remember('Owns a blue bicycle', 'Alice');
    expect(await keys()).toEqual(['alice-example', 'alice-example', 'alice-example']);
    expect(await resolveEntitySlugWithSource(engine, 'default', 'alice')).toEqual({ slug: 'alice-example', source: 'fallback_slugify' });
  });

  test('a recorded merge outranks a bare-name prefix guess, and a live page outranks the merge', async () => {
    await mergeFactEntity(engine, { sourceId: 'default', from: 'alice', to: 'alice-example' });
    await engine.putPage('people/alice-other', { title: 'Alice Other', type: 'person', compiled_truth: 'Someone else.' } as never);
    expect(await resolveEntitySlug(engine, 'default', 'alice')).toBe('alice-example');
    await remember('Owns a blue bicycle', 'alice');
    expect(new Set(await keys())).toEqual(new Set(['alice-example']));
    await engine.putPage('alice', { title: 'Alice', type: 'person', compiled_truth: 'A page.' } as never);
    expect(await resolveEntitySlug(engine, 'default', 'alice')).toBe('alice');
  });

  test('a page written later for the surviving key answers for the old name', async () => {
    await mergeFactEntity(engine, { sourceId: 'default', from: 'alice', to: 'alice-example' });
    await engine.putPage('people/alice-example', { title: 'Alice Example', type: 'person', compiled_truth: 'A page.' } as never);
    expect(await resolveEntitySlug(engine, 'default', 'alice')).toBe('people/alice-example');
    expect(await recall('alice')).toEqual(['Lives in Exampleville', 'Prefers short replies']);
    expect((await remember('Owns a blue bicycle', 'alice')).entity_slug).toBe('people/alice-example');
  });

  test('an ordinary rename alias does not redirect a fact key', async () => {
    await engine.executeRaw(`INSERT INTO slug_aliases (source_id, alias_slug, canonical_slug, notes) VALUES ('default', 'alice', 'alice-example', 'rename')`);
    expect(await resolveEntitySlug(engine, 'default', 'alice')).toBe('alice');
  });

  test('chained merges end at the last key; merging back is refused', async () => {
    await mergeFactEntity(engine, { sourceId: 'default', from: 'alice', to: 'alice-example' });
    await remember('Speaks two languages', 'A Example');
    await mergeFactEntity(engine, { sourceId: 'default', from: 'alice-example', to: 'a-example' });
    expect(await resolveEntitySlug(engine, 'default', 'alice')).toBe('a-example');
    expect((await recall('alice')).length).toBe(3);
    await expect(mergeFactEntity(engine, { sourceId: 'default', from: 'a-example', to: 'alice' })).rejects.toThrow(/already merged/);
  });

  test('exact duplicates are reported and kept', async () => {
    await remember('Prefers short replies', 'Alice Example');
    const report = await mergeFactEntity(engine, { sourceId: 'default', from: 'alice', to: 'alice-example' });
    expect(report.exact_duplicates.length).toBe(1);
    expect((await rows()).filter(r => r.expired_at === null).length).toBe(3);
  });

  test('a withdrawal scoped to the old key moves to the surviving one', async () => {
    await engine.executeRaw(`INSERT INTO fact_withdrawals (source_id, visibility, subject, fact_hash, withdrawn_at) VALUES ('default', 'world', 'alice', repeat('a', 64), now())`);
    await mergeFactEntity(engine, { sourceId: 'default', from: 'alice', to: 'alice-example' });
    expect(await engine.executeRaw('SELECT subject FROM fact_withdrawals')).toEqual([{ subject: 'alice-example' }]);
  });
});

describe('refusals change nothing', () => {
  test('a key with a page, a fact read from a page, an unknown key and one key twice', async () => {
    await remember('Prefers short replies', 'Alice');
    const merge = (from: string, to: string) => mergeFactEntity(engine, { sourceId: 'default', from, to });
    await expect(merge('alice', 'alice')).rejects.toThrow(/same key/);
    await expect(merge('alice', 'nobody-example')).rejects.toThrow(/nobody-example/);
    await expect(merge('nobody-example', 'alice')).rejects.toThrow(/nobody-example/);
    await remember('Lives in Exampleville', 'Alice Example');
    await engine.executeRaw(`UPDATE facts SET source_markdown_slug = 'notes/example' WHERE entity_slug = 'alice'`);
    await expect(merge('alice', 'alice-example')).rejects.toThrow(/read from a page/);
    await engine.executeRaw(`UPDATE facts SET source_markdown_slug = NULL`);
    await engine.putPage('alice', { title: 'Alice', type: 'person', compiled_truth: 'A page.' } as never);
    await expect(merge('alice', 'alice-example')).rejects.toThrow(/has a page/);
    expect(await keys()).toEqual(['alice', 'alice-example']);
    expect(await engine.executeRaw('SELECT 1 FROM slug_aliases')).toEqual([]);
  });
});

describe('gbrain facts merge-entity', () => {
  const run = async (args: string[]) => {
    const log = console.log, err = console.error; let out = '';
    console.log = console.error = (s: unknown) => { out += `${s}\n`; };
    try { return { code: await runFactsCommand(engine, ['merge-entity', ...args], { engine: 'pglite' } as never, 'default'), out }; }
    finally { console.log = log; console.error = err; }
  };

  test('previews by default, and --apply needs a backup file it does not overwrite', async () => {
    await remember('Prefers short replies', 'Alice');
    await remember('Lives in Exampleville', 'Alice Example');
    const before = await rows();
    const preview = await run(['alice', 'alice-example', '--json']);
    expect(preview.code).toBe(0);
    expect(JSON.parse(preview.out)).toMatchObject({ dry_run: true, moved: 1 });
    expect(await rows()).toEqual(before);
    expect((await run(['alice', 'alice-example', '--apply'])).code).toBe(1);
    expect(await rows()).toEqual(before);

    const file = join(dir, 'facts.json');
    expect((await run(['alice', 'alice-example', '--apply', '--backup', file])).code).toBe(0);
    expect(statSync(file).mode & 0o777).toBe(0o600);
    expect(JSON.parse(readFileSync(file, 'utf8')).facts).toEqual(before);
    expect(await keys()).toEqual(['alice-example', 'alice-example']);

    await remember('Speaks two languages', 'A Example');
    expect((await run(['alice-example', 'a-example', '--apply', '--backup', file])).code).toBe(1);
    expect(await keys()).toEqual(['alice-example', 'alice-example', 'a-example']);
  });
});
