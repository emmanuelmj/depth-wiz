export function setupWorkspacePanel({ onOpen = () => {} } = {}) {
  const app = document.getElementById('app-container');
  const panel = document.getElementById('workspace-panel');
  const toggle = document.getElementById('btn-toggle-panel');
  const close = document.getElementById('btn-close-panel');
  const backdrop = document.getElementById('panel-backdrop');
  const importButton = document.getElementById('btn-import-image');
  if (![app, panel, toggle, close, backdrop, importButton].every(Boolean)) {
    throw new Error('Workspace panel markup is incomplete');
  }
  const tabs = [...panel.querySelectorAll('[data-panel-tab]')];
  const sections = tabs.map((tab) => document.getElementById(tab.getAttribute('aria-controls')));
  if (!tabs.length || sections.some((section) => !section)) {
    throw new Error('Workspace tabs need matching control sections');
  }
  const scroll = panel.querySelector('.panel-scroll');
  const background = [...document.querySelectorAll('.top-bar, .viewport-center, .transect-drawer')];
  const compact = window.matchMedia('(max-width: 900px)');
  const events = new AbortController();
  const listen = (target, event, handler, capture = false) =>
    target.addEventListener(event, handler, { signal: events.signal, capture });
  let active = 'view';
  let desktopOpen = true;
  let open = !compact.matches;

  function select(name, { focus = false } = {}) {
    const chosen = tabs.find((tab) => tab.dataset.panelTab === name);
    if (!chosen) throw new Error(`Unknown workspace section: ${name}`);
    const focusWasInside = sections.some((section) => section.contains(document.activeElement));
    for (const [index, tab] of tabs.entries()) {
      const selected = tab === chosen;
      tab.setAttribute('aria-selected', String(selected));
      tab.tabIndex = selected ? 0 : -1;
      sections[index].hidden = !selected;
    }
    active = name;
    scroll.scrollTop = 0;
    if (focus || focusWasInside) chosen.focus();
  }

  function synchronize() {
    const modal = open && compact.matches;
    app.dataset.panelOpen = String(open);
    panel.hidden = !open;
    toggle.setAttribute('aria-expanded', String(open));
    toggle.setAttribute('aria-label', open ? 'Hide controls' : 'Show controls');
    backdrop.hidden = !modal;
    for (const target of background) target.inert = modal;
    if (modal) {
      panel.setAttribute('role', 'dialog');
      panel.setAttribute('aria-modal', 'true');
    } else {
      panel.removeAttribute('role');
      panel.removeAttribute('aria-modal');
    }
  }

  function setOpen(value, { restoreFocus = true } = {}) {
    const changed = open !== value;
    const focusWasInside = panel.contains(document.activeElement);
    open = value;
    if (!compact.matches) desktopOpen = open;
    synchronize();
    if (open && changed) {
      onOpen();
      if (compact.matches) tabs.find((tab) => tab.dataset.panelTab === active).focus();
    } else if (!open && restoreFocus && focusWasInside) {
      toggle.focus();
    }
  }

  function show(name) {
    select(name);
    setOpen(true);
  }

  listen(toggle, 'click', () => setOpen(!open));
  listen(close, 'click', () => setOpen(false));
  listen(backdrop, 'click', () => setOpen(false));
  listen(importButton, 'click', () => {
    show('scene');
    document.getElementById('import-panel').open = true;
    document.getElementById('upload-dropzone').focus();
  });
  for (const tab of tabs) {
    listen(tab, 'click', () => select(tab.dataset.panelTab));
    listen(tab, 'keydown', (event) => {
      const index = tabs.indexOf(tab);
      const next = {
        ArrowRight: (index + 1) % tabs.length,
        ArrowLeft: (index + tabs.length - 1) % tabs.length,
        Home: 0,
        End: tabs.length - 1,
      }[event.key];
      if (next === undefined) return;
      event.preventDefault();
      select(tabs[next].dataset.panelTab, { focus: true });
    });
  }
  listen(panel, 'keydown', (event) => event.stopPropagation());
  listen(document, 'keydown', (event) => {
    if (!open || !compact.matches) return;
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      setOpen(false);
    } else if (event.key === 'Tab') {
      const focusable = [...panel.querySelectorAll('button, input, select, textarea, summary, a[href], [tabindex]')]
        .filter((node) => !node.matches(':disabled') && node.tabIndex >= 0 && node.checkVisibility());
      const first = focusable[0], last = focusable.at(-1);
      if (event.shiftKey && (document.activeElement === first || !panel.contains(document.activeElement))) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && (document.activeElement === last || !panel.contains(document.activeElement))) {
        event.preventDefault();
        first.focus();
      }
    }
  }, true);
  listen(compact, 'change', () => setOpen(compact.matches ? false : desktopOpen));
  select(active);
  synchronize();

  return {
    select,
    show,
    closeOverlay({ restoreFocus = true } = {}) {
      if (compact.matches) setOpen(false, { restoreFocus });
    },
    dispose() {
      setOpen(false, { restoreFocus: false });
      events.abort();
    },
  };
}
