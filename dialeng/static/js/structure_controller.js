(function initializeStructureController(global) {
    class StructureController {
        plan(orderedIds, resolveUnit) {
            if (!Array.isArray(orderedIds)) {
                return {valid: false, reason: 'invalid_order', units: []};
            }
            if (new Set(orderedIds).size !== orderedIds.length) {
                return {valid: false, reason: 'duplicate_id', units: []};
            }
            const units = orderedIds.map(cellId => resolveUnit(cellId));
            if (units.some(unit => !unit?.cellEl || !unit?.addRowEl)) {
                return {valid: false, reason: 'missing_unit', units: []};
            }
            return {valid: true, reason: null, units};
        }

        apply(root, leadingAddRow, units, movedCell) {
            const order = [leadingAddRow];
            for (const {cellEl, addRowEl} of units) order.push(cellEl, addRowEl);

            // Remove obsolete nodes first. Deleting one cell must not shift
            // every following cell through the DOM.
            const keep = new Set(order);
            const current = Array.from(root.children);
            for (const child of current) {
                if (!keep.has(child)) child.remove();
            }

            // Walk from the destination end so a long cut/paste usually moves
            // the cut cells, leaving the intervening editors attached.
            const movingDown = movedCell && current.indexOf(movedCell) < order.indexOf(movedCell);
            // Even moveBefore can reset a textarea selection. Arrange both
            // sides around the focused child without moving that child.
            const active = document.activeElement?.closest('#cells > *');
            const pivot = active && keep.has(active) ? order.indexOf(active) : (movingDown ? 0 : order.length);
            const place = (node, before) => {
                if (root.moveBefore && node.parentNode === root) root.moveBefore(node, before);
                else root.insertBefore(node, before);
            };
            for (let i = 1; i < pivot; i++) {
                const next = order[i - 1].nextElementSibling;
                if (next !== order[i]) place(order[i], next);
            }
            for (let i = order.length - 1; i > pivot; i--) {
                const next = order[i + 1] || null;
                const previous = next ? next.previousElementSibling : root.lastElementChild;
                if (previous !== order[i]) place(order[i], next);
            }
        }
    }

    global.DialengStructureController = StructureController;
    global.dialengStructure = new StructureController();
})(typeof window === 'undefined' ? globalThis : window);
