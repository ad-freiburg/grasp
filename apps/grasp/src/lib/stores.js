import { writable } from 'svelte/store';

// set by trace provenance to scroll the history to the tool call that showed
// a query item: { historyIndex, tool, args, text }
export const provenanceJump = writable(null);
