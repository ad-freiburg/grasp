<script>
  import { getContext, tick } from 'svelte';
  import MessageCard from './MessageCard.svelte';
  import MarkdownContent from '../common/MarkdownContent.svelte';
  import SparqlBlock from '../common/SparqlBlock.svelte';
  import AnalyzeResultView from '../common/AnalyzeResultView.svelte';
  import AnnotationsResult from './AnnotationsResult.svelte';
  import ExamplesResult from './ExamplesResult.svelte';
  import SearchResults from './SearchResults.svelte';
  import ShapesResult from './ShapesResult.svelte';
  import BooleanResult from './BooleanResult.svelte';
  import TableResult from './TableResult.svelte';
  import ProvenancePanel from './ProvenancePanel.svelte';
  import CallRow from './CallRow.svelte';
  import ItemHead from './ItemHead.svelte';
  import { provenanceJump } from '../../stores.js';
  import { STATUS } from '../../utils/provenance.js';
  import {
    flattenFunctionArgs,
    nestBulletsUnderEnumeration
  } from '../../utils/formatters.js';

  export let message;

  // old outputs and shares have plain string results
  $: result =
    typeof message?.result === 'string'
      ? { type: 'text', formatted: message.result }
      : message?.result ?? null;

  const COLLAPSED_TOOL_NAMES = new Set(['analyze', 'load']);
  const PRIMARY_INPUT_KEYS = ['input', 'user_input', 'url', 'uri', 'query', 'text', 'prompt'];
  const ARG_PREVIEW_MAX = 40;

  let showExtraArgs = false;

  let sparql = null;
  let analyzeEntries = [];
  let loadImagePayload = null;
  let showLoadImageLinkFallback = false;
  let activeLoadImageUrl = '';

  $: toolName = typeof message?.name === 'string' ? message.name : '';
  $: shouldCollapseArgs = COLLAPSED_TOOL_NAMES.has(toolName);
  $: flattened = flattenFunctionArgs(message?.args ?? {});

  let argChips = [];
  $: {
    sparql = null;
    argChips = [];
    for (const [index, entry] of flattened.entries()) {
      if (entry.key === 'sparql') {
        sparql = entry.value;
        continue;
      }
      argChips.push({
        id: `${entry.key}-${index}`,
        key: entry.key,
        fullValue: toPreviewText(entry.value),
        previewValue: truncatePreview(toPreviewText(entry.value), ARG_PREVIEW_MAX)
      });
    }
  }

  $: primaryArgChipId = shouldCollapseArgs ? pickPrimaryArgChipId(argChips) : null;
  $: primaryArgChip =
    shouldCollapseArgs && primaryArgChipId
      ? argChips.find((chip) => chip.id === primaryArgChipId) ?? null
      : null;
  $: hiddenArgChips =
    shouldCollapseArgs && primaryArgChip
      ? argChips.filter((chip) => chip.id !== primaryArgChip.id)
      : shouldCollapseArgs
        ? [...argChips]
        : [];
  $: if (!shouldCollapseArgs) {
    showExtraArgs = false;
  }

  $: analyzeEntries = parseAnalyzeResults(toolName, result?.formatted);
  $: loadImagePayload = parseLoadImageResult(toolName, result?.formatted);
  $: {
    const nextUrl = loadImagePayload?.url ?? '';
    if (nextUrl !== activeLoadImageUrl) {
      activeLoadImageUrl = nextUrl;
      showLoadImageLinkFallback = false;
    }
  }

  const qleverLink = null;

  // where the items in the arguments come from, compared with the calls
  // before; chips are marked by the status of their first item
  const provenance = message?.provenance ?? null;
  const sparqlItems = (provenance?.items ?? []).some((item) => item.spans.length > 0);
  const chipItems = new Map();
  for (const item of provenance?.items ?? []) {
    for (const key of item.args ?? []) {
      if (!chipItems.has(key)) chipItems.set(key, item);
    }
  }

  function chipTitle(chip) {
    const item = chipItems.get(chip.key);
    const title = `${chip.key}: ${chip.fullValue}`;
    if (!item) return title;
    const status = STATUS[item.status]?.title ?? item.status;
    return `${title}\n${status}${item.shown_by ? `, click to see step ${item.shown_by.step}` : ''}`;
  }

  function jumpToShown(chip) {
    const ref = chipItems.get(chip.key)?.shown_by;
    if (ref) provenanceJump.set({ ref, prefer: 'result' });
  }

  // the items this call showed first that later calls or answers use; the
  // result marks where it shows them, a chip lists those it shows nowhere
  const laterUses = getContext('laterUses');
  $: later = [...($laterUses?.get(message?.id)?.values() ?? [])];
  let resultEl;
  let wrapEl;
  let unmarked = [];
  let tip = null;
  // entries of the marked parts, read when opening a tip
  const laterParts = new WeakMap();
  $: if (resultEl) markLater(later);

  async function markLater(later) {
    await tick();
    const marked = new Map();
    unmarked = [];
    for (const entry of later) {
      const parts = (entry.item.shown_by?.result_paths ?? []).flatMap((path) => [
        ...resultEl.querySelectorAll(`[data-path="${CSS.escape(path)}"]`)
      ]);
      if (parts.length === 0) unmarked.push(entry);
      for (const part of parts) {
        if (!marked.has(part)) marked.set(part, []);
        marked.get(part).push(entry);
      }
    }
    for (const part of resultEl.querySelectorAll('[data-later]')) {
      if (marked.has(part)) continue;
      delete part.dataset.later;
      part.removeAttribute('tabindex');
    }
    for (const [part, entries] of marked) {
      const uses = entries.flatMap((entry) => entry.uses);
      part.dataset.later = [...new Set(uses.map((use) => use.short))].join(', ');
      part.tabIndex = 0;
      laterParts.set(part, entries);
    }
  }

  function openTip(target, entries) {
    const wrap = wrapEl.getBoundingClientRect();
    const rect = target.getBoundingClientRect();
    const width = Math.min(360, wrap.width);
    tip = {
      entries,
      target,
      width,
      left: Math.max(0, Math.min(rect.left - wrap.left, wrap.width - width)),
      top: rect.bottom - wrap.top + 4
    };
  }

  // clicks on links in a marked part follow the link
  function handleResultEvent(event) {
    if (event.type === 'keydown' && event.key !== 'Enter') return;
    if (event.target.closest('a')) return;
    const part = event.target.closest('[data-later]');
    if (!part || !resultEl.contains(part)) return;
    event.preventDefault();
    if (tip?.target === part) tip = null;
    else openTip(part, laterParts.get(part) ?? []);
  }

  function handleWindowClick(event) {
    if (!tip || wrapEl?.contains(event.target) || tip.target.contains(event.target)) return;
    tip = null;
  }

  function handleWindowKeydown(event) {
    if (tip && event.key === 'Escape') tip = null;
  }

  function jumpToUse(use) {
    tip = null;
    provenanceJump.set(
      use.ref ? { ref: use.ref, prefer: 'args' } : { answer: use.answer, spans: use.spans }
    );
  }

  // step and time limits after this call, only set with show_limits
  const limits = message?.limits ?? null;
  const limitParts = limits
    ? [
        `Step ${limits.steps} of ${limits.max_steps}`,
        ...(typeof limits.max_time === 'number'
          ? [`${Math.round(limits.elapsed)} s of ${Math.round(limits.max_time)} s`]
          : [])
      ]
    : [];
  const limitReached =
    limits !== null &&
    (limits.steps >= limits.max_steps ||
      (typeof limits.max_time === 'number' && limits.elapsed >= limits.max_time));

  function pickPrimaryArgChipId(chips) {
    if (!Array.isArray(chips) || chips.length === 0) return null;
    for (const preferredKey of PRIMARY_INPUT_KEYS) {
      const match = chips.find(
        (chip) => chip.key === preferredKey || chip.key.endsWith(`.${preferredKey}`)
      );
      if (match) return match.id;
    }
    return chips[0].id;
  }

  function parseAnalyzeResults(name, value) {
    if (name !== 'analyze' || typeof value !== 'string') return [];
    const trimmed = value.trim();
    if (!trimmed) return [];

    try {
      const parsed = JSON.parse(trimmed);
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return [];

      return Object.entries(parsed).map(([modelName, modelValue]) => {
        if (modelValue && typeof modelValue === 'object' && !Array.isArray(modelValue)) {
          return {
            modelName,
            kind: 'structured',
            payload: modelValue
          };
        }

        return {
          modelName,
          kind: 'markdown',
          markdown: typeof modelValue === 'string' ? modelValue : String(modelValue ?? '')
        };
      });
    } catch {
      return [];
    }
  }

  function parseLoadImageResult(name, value) {
    if (name !== 'load' || typeof value !== 'string') return null;
    const trimmed = value.trim();
    if (!trimmed) return null;

    try {
      const parsed = JSON.parse(trimmed);
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null;
      if (parsed.type !== 'image_url') return null;

      const url = parsed?.image_url?.url;
      if (typeof url !== 'string' || !url.trim()) return null;

      return { url: url.trim() };
    } catch {
      return null;
    }
  }

  function handleLoadImageError() {
    showLoadImageLinkFallback = true;
  }
</script>

<svelte:window on:click={handleWindowClick} on:keydown={handleWindowKeydown} />

<MessageCard title="Function Call" accent="var(--color-uni-yellow)">
  <svelte:fragment slot="meta">
    <div class="meta-group">
      {#if message?.name}
        <span class="function-chip">
          <span class="function-chip__key">function</span>
          <span class="function-chip__value">{message.name}</span>
        </span>
      {/if}
      {#if shouldCollapseArgs}
        {#if primaryArgChip}
          <span class="arg-chip" title={`${primaryArgChip.key}: ${primaryArgChip.fullValue}`}>
            <span class="arg-chip__key">{primaryArgChip.key}</span>
            <span class="arg-chip__value">{primaryArgChip.previewValue}</span>
          </span>
        {/if}

        {#if hiddenArgChips.length > 0}
          <button
            type="button"
            class="arg-toggle"
            on:click={() => (showExtraArgs = !showExtraArgs)}
            aria-expanded={showExtraArgs}
            aria-label={showExtraArgs ? 'Show fewer attributes' : 'Show more attributes'}
            title={showExtraArgs ? 'Show fewer attributes' : 'Show more attributes'}
          >
            {#if showExtraArgs}
              ▲
            {:else}
              ▼
            {/if}
          </button>
        {/if}
      {:else}
        {#each argChips as chip (chip.id)}
          {@const item = chipItems.get(chip.key)}
          {@const chipClass = `arg-chip${item ? ` arg-chip--${item.status}` : ''}`}
          <!-- chips of items a call before showed jump to that call -->
          {#if item?.shown_by}
            <button
              type="button"
              class={chipClass}
              title={chipTitle(chip)}
              data-arg={chip.key}
              on:click={() => jumpToShown(chip)}
            >
              <span class="arg-chip__key">{chip.key}</span>
              <span
                class="arg-chip__value"
                class:arg-chip__value--truncated={chip.previewValue !== chip.fullValue}
                data-full={chip.fullValue}
              >
                {chip.previewValue}
              </span>
            </button>
          {:else}
            <span class={chipClass} title={chipTitle(chip)} data-arg={chip.key}>
              <span class="arg-chip__key">{chip.key}</span>
              <span
                class="arg-chip__value"
                class:arg-chip__value--truncated={chip.previewValue !== chip.fullValue}
                data-full={chip.fullValue}
              >
                {chip.previewValue}
              </span>
            </span>
          {/if}
        {/each}
      {/if}

      {#if unmarked.length}
        <button
          type="button"
          class="later-chip"
          title="Items this call showed first that later calls or answers use"
          on:click={(event) => {
            if (tip?.target === event.currentTarget) tip = null;
            else openTip(event.currentTarget, unmarked);
          }}
        >
          {unmarked.length} used later
        </button>
      {/if}
    </div>
  </svelte:fragment>

  {#if shouldCollapseArgs && showExtraArgs && hiddenArgChips.length > 0}
    <div class="arg-details" aria-label="Additional function arguments">
      {#each hiddenArgChips as chip (chip.id)}
        <span class="arg-chip arg-chip--linebreak" title={`${chip.key}: ${chip.fullValue}`}>
          <span class="arg-chip__key">{chip.key}</span>
          <span class="arg-chip__value">{chip.previewValue}</span>
        </span>
      {/each}
    </div>
  {/if}

  <!-- data attributes mark where provenance highlights items -->
  {#if sparql}
    <div data-arg="sparql">
      {#if sparqlItems}
        <ProvenancePanel {sparql} {qleverLink} trace={provenance} legend={false} />
      {:else}
        <SparqlBlock code={sparql} qleverLink={qleverLink} label="SPARQL" />
      {/if}
    </div>
  {/if}

  <!-- data-later on result parts marks the items later calls use -->
  <div class="later-wrap" bind:this={wrapEl}>
  <!-- svelte-ignore a11y_no_static_element_interactions -->
  <div
    data-part="result"
    class="result"
    bind:this={resultEl}
    on:click={handleResultEvent}
    on:keydown={handleResultEvent}
  >
  {#if analyzeEntries.length > 0}
    {#each analyzeEntries as entry, index (`${entry.modelName}-${index}`)}
      {#if entry.kind === 'structured'}
        <AnalyzeResultView payload={entry.payload} modelName={entry.modelName} raw={index === 0 ? result.formatted : ''} />
      {:else}
        <section class="analyze-markdown">
          <header class="analyze-markdown__header">
            {#if entry.modelName}
              <span class="analyze-markdown__model-chip">{entry.modelName}</span>
            {/if}
          </header>
          <MarkdownContent content={entry.markdown} />
        </section>
      {/if}
    {/each}
  {:else if result?.type === 'search'}
    <SearchResults {result} />
  {:else if result?.type === 'boolean'}
    <BooleanResult {result} />
  {:else if result?.type === 'table'}
    <TableResult {result} />
  {:else if result?.type === 'sparql_qa_examples'}
    <ExamplesResult {result} />
  {:else if result?.type === 'shapes'}
    <ShapesResult {result} />
  {:else if result?.type === 'cea_annotations' || result?.type === 'el_annotations'}
    <AnnotationsResult {result} />
  {:else if loadImagePayload}
    <section class="load-image-preview" aria-label="Loaded image preview">
      {#if !showLoadImageLinkFallback}
        <img
          class="load-image-preview__image"
          src={loadImagePayload.url}
          alt="Loaded entity preview"
          loading="lazy"
          on:error={handleLoadImageError}
        />
      {:else}
        <a
          class="load-image-preview__link"
          href={loadImagePayload.url}
          target="_blank"
          rel="noopener noreferrer"
        >
          Open image source
        </a>
      {/if}
    </section>
  {:else if result?.formatted}
    <MarkdownContent content={nestBulletsUnderEnumeration(result.formatted)} />
  {/if}
  </div>

  {#if tip}
    <div
      class="tip"
      role="dialog"
      style={`left:${tip.left}px;top:${tip.top}px;width:${tip.width}px;`}
    >
      {#each tip.entries as { item, uses } (item.identifier)}
        <ItemHead {item} />
        <div class="tip__calls">
          {#each uses as use}
            <CallRow
              what={`Used by ${use.text}`}
              tool={use.tool}
              args={use.args}
              on:click={() => jumpToUse(use)}
            />
          {/each}
        </div>
      {/each}
    </div>
  {/if}
  </div>

  {#if limitParts.length}
    <footer class="limits" class:limits--reached={limitReached}>
      {limitParts.join(' · ')}{limitReached ? ' · limit reached' : ''}
    </footer>
  {/if}
</MessageCard>

<style>
  .function-chip {
    display: inline-flex;
    align-items: center;
    gap: var(--spacing-xs);
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    background: #fff;
    border: 1px solid rgba(190, 170, 60, 0.6);
    font-size: 0.75rem;
    white-space: nowrap;
  }

  .function-chip__key {
    font-weight: 700;
    color: var(--color-uni-yellow);
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }

  .function-chip__value {
    color: var(--text-primary);
  }

  .arg-chip {
    display: inline-flex;
    align-items: flex-start;
    gap: var(--spacing-xs);
    padding: 0.25rem 0.65rem;
    border-radius: var(--radius-sm);
    background: #fff;
    border: 1px solid rgba(190, 170, 60, 0.6);
    font-size: 0.75rem;
    max-width: min(100%, 560px);
    min-width: 0;
  }

  button.arg-chip {
    font: inherit;
    font-size: 0.75rem;
    color: inherit;
    text-align: left;
    cursor: pointer;
  }

  /* chips with an item, colored like the items of a query */
  .arg-chip--retrieved {
    border-color: rgb(0, 190, 155);
    background: rgba(0, 166, 135, 0.08);
  }

  .arg-chip--verified {
    border-color: rgb(230, 200, 40);
    background: rgba(230, 200, 40, 0.1);
  }

  .arg-chip--noted {
    border-color: rgb(110, 140, 235);
    background: rgba(110, 140, 235, 0.1);
  }

  .arg-chip--unverified {
    border-color: rgb(245, 90, 90);
    background: rgba(235, 70, 70, 0.08);
  }

  .arg-chip__key {
    font-weight: 700;
    color: var(--color-uni-yellow);
    flex: 0 0 auto;
  }

  .arg-chip__value {
    color: var(--text-primary);
    min-width: 0;
    white-space: normal;
    overflow-wrap: anywhere;
    word-break: break-word;
  }

  .arg-toggle {
    appearance: none;
    border: 1px solid rgba(190, 170, 60, 0.5);
    background: rgba(190, 170, 60, 0.08);
    color: var(--text-primary);
    border-radius: var(--radius-sm);
    padding: 0.2rem 0.5rem;
    font-size: 0.72rem;
    font-weight: 600;
    cursor: pointer;
    text-transform: lowercase;
  }

  .arg-toggle:hover {
    background: rgba(190, 170, 60, 0.16);
  }

  .arg-details {
    margin-top: var(--spacing-xs);
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: var(--spacing-xs);
  }

  .arg-chip--linebreak {
    display: inline-flex;
    width: auto;
    max-width: 100%;
  }

  .arg-chip--linebreak .arg-chip__value {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    overflow-wrap: normal;
    word-break: normal;
  }

  .arg-chip--linebreak .arg-chip__key {
    white-space: nowrap;
  }

  .analyze-markdown {
    display: grid;
    gap: var(--spacing-sm);
    padding: var(--spacing-md);
    border: 1px solid rgba(52, 74, 154, 0.15);
    border-radius: var(--radius-md);
    background: linear-gradient(180deg, rgba(52, 74, 154, 0.04), rgba(255, 255, 255, 0.9));
  }

  .analyze-markdown__header {
    display: flex;
    align-items: center;
    justify-content: flex-end;
  }

  .analyze-markdown__model-chip {
    border: 1px solid rgba(52, 74, 154, 0.22);
    border-radius: 999px;
    padding: 0.15rem 0.55rem;
    font-size: 0.72rem;
    color: var(--color-uni-blue);
    background: rgba(52, 74, 154, 0.08);
    white-space: nowrap;
  }

  .load-image-preview {
    display: grid;
    gap: var(--spacing-sm);
    padding: var(--spacing-sm);
    border: 1px solid rgba(190, 170, 60, 0.28);
    border-radius: var(--radius-md);
    background: linear-gradient(180deg, rgba(190, 170, 60, 0.06), rgba(255, 255, 255, 0.92));
  }

  .load-image-preview__image {
    display: block;
    width: min(100%, 640px);
    max-width: 100%;
    height: auto;
    border-radius: var(--radius-sm);
    border: 1px solid rgba(0, 0, 0, 0.08);
    background: #fff;
  }

  .load-image-preview__link {
    color: var(--color-uni-blue);
    text-decoration: underline;
    text-decoration-color: rgba(52, 74, 154, 0.45);
    width: fit-content;
    max-width: 100%;
    overflow-wrap: anywhere;
    word-break: break-word;
  }

  @media (max-width: 720px) {
    .arg-chip--linebreak {
      max-width: min(100%, 420px);
    }
  }

  .later-chip {
    padding: 0.25rem 0.65rem;
    border-radius: var(--radius-sm);
    border: 1px solid rgba(52, 74, 154, 0.35);
    background: rgba(52, 74, 154, 0.06);
    font: inherit;
    font-size: 0.75rem;
    color: var(--color-uni-blue);
    cursor: pointer;
  }

  .later-wrap {
    position: relative;
  }

  .result :global([data-later]) {
    cursor: pointer;
    border-radius: 3px;
    background: rgba(52, 74, 154, 0.07);
  }

  .result :global([data-later]:hover),
  .result :global([data-later]:focus-visible) {
    background: rgba(52, 74, 154, 0.14);
    outline: none;
  }

  /* the steps and answers using the item */
  .result :global([data-later]::after) {
    content: '→ ' attr(data-later);
    margin-left: 0.35rem;
    padding: 0 0.3rem;
    border-radius: 999px;
    background: rgba(52, 74, 154, 0.12);
    color: var(--color-uni-blue);
    font-size: 0.7rem;
    font-weight: 600;
    white-space: nowrap;
  }

  .tip {
    position: absolute;
    z-index: 20;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
    padding: 0.55rem 0.7rem;
    background: #fff;
    border: 1px solid rgba(52, 74, 154, 0.3);
    border-radius: var(--radius-sm);
    box-shadow: 0 12px 28px rgba(15, 15, 47, 0.18);
    font-size: 0.85rem;
  }

  .tip__calls {
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
    padding-top: 0.35rem;
    border-top: 1px solid rgba(52, 74, 154, 0.12);
  }

  .limits {
    margin-top: var(--spacing-sm);
    font-size: 0.75rem;
    color: var(--text-subtle);
    text-align: right;
  }

  .limits--reached {
    color: var(--color-uni-red);
    font-weight: 600;
  }

</style>
