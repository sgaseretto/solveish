async ([notes, cycles, policy]) => {
    // The old implementation runs only in the baseline page. Both policies
    // use the same server behavior, order validation, HTMX bindings and save path.
    if (policy === 'full') {
        window.dialengStructure.apply = (root, leadingAddRow, units) => {
            const fragment = document.createDocumentFragment();
            fragment.appendChild(leadingAddRow);
            units.forEach(unit => {
                fragment.appendChild(unit.cellEl);
                fragment.appendChild(unit.addRowEl);
            });
            root.replaceChildren(fragment);
        };
    }
    const timing = performance.getEntriesByType('resource');
    const markdown = timing.filter(e => e.name.endsWith('/render-markdown'));
    const result = {
        load: performance.getEntriesByType('navigation')[0].loadEventEnd,
        previews: Math.max(...markdown.map(e => e.responseEnd)),
        markdown: markdown.length,
        ping: [], edit: [], add: [], move: [], delete: [], reconcile: [], edits: {}
    };
    const root = document.getElementById('cells');
    const cells = () => [...root.querySelectorAll(':scope > .cell')];
    const now = () => performance.now();
    const original = reconcileCellStructure;
    reconcileCellStructure = options => {
        const start = now();
        const ok = original(options);
        result.reconcile.push(now() - start);
        return ok;
    };
    // Wait for server-confirmed DOM changes, including layout, without
    // Playwright click delays or polling at a fixed animation frame rate.
    async function measure(kind, action, target, done) {
        const committed = new Promise((resolve, reject) => {
            const timer = setTimeout(() => reject(Error(kind + ' timed out')), 10000);
            const observer = new MutationObserver(() => {
                if (!done()) return;
                clearTimeout(timer);
                observer.disconnect();
                resolve();
            });
            observer.observe(target, {childList: true, attributes: true});
        });
        const start = now();
        action();
        await committed;
        await waitForNotebookWrites();
        void root.offsetHeight;
        result[kind].push(now() - start);
    }
    for (let i = 0; i < 50; i++) {
        const start = now();
        const r = await fetch('/healthz', {cache:'no-store'});
        if (!r.ok) throw Error(r.status);
        await r.text();
        result.ping.push(now() - start);
    }
    const start = now();
    for (let i = 0; i < cycles * 4; i++) {
        const id = notes[i % notes.length];
        const source = document.getElementById('source-' + id);
        const version = document.getElementById('version-' + id);
        const old = version.value;
        document.getElementById('preview-' + id).dispatchEvent(new MouseEvent('dblclick', {bubbles:true}));
        source.value = result.edits[id] = 'Edit ' + i + ' to **this note**';
        source.dispatchEvent(new Event('input', {bubbles:true}));
        await measure('edit', () => source.blur(), version, () => old !== version.value);
    }
    const count = cells().length;
    const index = Math.floor(count / 2);
    const structuralStart = now();
    for (let i = 0; i < cycles; i++) {
        const row = root.querySelectorAll(':scope > .add-row')[index];
        await measure('add', () => row.querySelector('[onclick*="note"]').click(),
            root, () => cells().length === count + 1);
        const cell = cells()[index];
        await measure('move', () => cell.querySelector('[title="Move up"]').click(),
            root, () => cells()[index-1] === cell);
        await measure('delete', () => cell.querySelector('.btn-delete').click(),
            root, () => !cell.isConnected);
    }
    result.structural = now() - structuralStart;
    result.batch = now() - start;
    if (result.reconcile.length !== cycles * 3) throw Error('Unexpected number of updates');
    const children = [...root.children];
    if (children.length !== 2 * count + 1 ||
        children.some((node, i) => !node.classList.contains(i % 2 ? 'cell' : 'add-row'))) {
        throw Error('Invalid cell and add-row order');
    }
    const save = now();
    document.getElementById('save-btn').click();
    while (!document.querySelector('#notebook-save-state.saved')) {
        if (now() - save > 10000) throw Error('save timed out');
        await new Promise(resolve => setTimeout(resolve, 2));
    }
    result.save = now() - save;
    result.ids = cells().map(c => c.id.slice(5));
    return result;
}
