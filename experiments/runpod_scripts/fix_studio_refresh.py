"""Apply to RunPod with: /opt/venv/bin/python fix_studio_refresh.py"""
from pathlib import Path
from datetime import datetime
import ast
import re
import importlib.util

HELPER = r'''
// VF_STABLE_REFRESH_V1
let vfFetching = false;
function vfSetHTML(id, html) {
  const root = document.getElementById(id);
  if (!root || root.dataset.vfHtml === html) return;
  const selection = window.getSelection();
  if (root.contains(document.activeElement) ||
      (selection && !selection.isCollapsed &&
       (root.contains(selection.anchorNode) || root.contains(selection.focusNode)))) return;
  const template = document.createElement('template');
  template.innerHTML = html;
  const key = n => n.nodeType === 1
    ? (n.getAttribute('data-vf-key') || n.id ||
       (/^(IMG|VIDEO|AUDIO)$/.test(n.tagName) ? n.tagName + ':' + n.getAttribute('src') : '')) : '';
  function sync(old, fresh) {
    if (old.nodeType !== fresh.nodeType || old.nodeName !== fresh.nodeName) {
      old.replaceWith(fresh.cloneNode(true)); return;
    }
    if (old.nodeType !== 1) {
      if (old.nodeValue !== fresh.nodeValue) old.nodeValue = fresh.nodeValue;
      return;
    }
    // Browser-owned playback, expanded details and form state remain intact.
    for (const attr of [...old.attributes]) {
      if (attr.name === 'open' && old.tagName === 'DETAILS') continue;
      if (!fresh.hasAttribute(attr.name)) old.removeAttribute(attr.name);
    }
    for (const attr of [...fresh.attributes]) {
      if (old.getAttribute(attr.name) !== attr.value) old.setAttribute(attr.name, attr.value);
    }
    if (/^(VIDEO|AUDIO|INPUT|TEXTAREA|SELECT)$/.test(old.tagName)) return;
    children(old, fresh);
  }
  function children(old, fresh) {
    const available = [...old.childNodes];
    const used = new Set();
    [...fresh.childNodes].forEach((node, index) => {
      const wanted = key(node);
      let match = wanted ? available.find(n => !used.has(n) && key(n) === wanted)
        : available.find(n => !used.has(n) && !key(n) && n.nodeName === node.nodeName);
      if (!match) match = node.cloneNode(true);
      used.add(match);
      if (old.childNodes[index] !== match) old.insertBefore(match, old.childNodes[index] || null);
      sync(match, node);
    });
    for (const node of available) if (!used.has(node)) node.remove();
  }
  children(root, template.content);
  root.dataset.vfHtml = html;
}
'''

paths = [Path('src/veriframe/ui.py')]
spec = importlib.util.find_spec('veriframe.ui')
if spec and spec.origin:
    paths.append(Path(spec.origin))
paths = list(dict.fromkeys(p.resolve() for p in paths if p.exists()))
changes = []
for path in paths:
    source = path.read_text()
    if '// VF_STABLE_REFRESH_V1' in source:
        print(f'Already updated: {path}')
        continue
    start = source.index('async function loadState() {')
    end = source.index('async function generatePlan()', start)
    section = source[start:end]
    section = section.replace('?t=${Date.now()}', '')
    count = 0
    for name in ('castLineupBox', 'castGrid', 'sbPagesGrid', 'masterBox', 'shotGrid'):
        ending = r"[\s\S]*?\.join\(''\)" if name in ('castGrid', 'sbPagesGrid', 'shotGrid') else r"[\s\S]*?"
        pattern = r"document\.getElementById\('" + name + r"'\)\.innerHTML = (" + ending + r");\n"
        section, changed = re.subn(pattern, lambda m: "vfSetHTML('" + name + "', " + m[1] + ");\n", section)
        count += changed
    if count != 5:
        raise SystemExit(f'STOP: expected 5 display sections in {path}, found {count}. No files changed.')
    section = section.replace(
        "if (data.script) document.getElementById('scriptBox').textContent = JSON.stringify(data.script, null, 2);",
        "if (data.script) { const box = document.getElementById('scriptBox'); const text = JSON.stringify(data.script, null, 2); if (box.textContent !== text) box.textContent = text; }")
    section = section.replace('return `<div class="card">', 'return `<div class="card" data-vf-key="${s.shot_id}">')
    section = section.replace('async function loadState() {', '''async function loadState() {
  if (vfFetching || document.hidden) return;
  vfFetching = true;
  try {''', 1)
    last = section.rfind('}')
    section = section[:last] + '''  } catch (error) {
    console.warn('Studio state update failed:', error);
  } finally {
    vfFetching = false;
  }
''' + section[last:]
    updated = source[:start] + HELPER + '\n' + section + source[end:]
    updated = updated.replace('setInterval(loadState, 4000);', 'setInterval(loadState, 8000);')
    ast.parse(updated)
    changes.append((path, source, updated))

for path, source, updated in changes:
    backup = path.with_name(path.name + '.before_refresh_fix_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    backup.write_text(source)
    path.write_text(updated)
    print(f'Updated: {path}\nBackup: {backup}')
print('Restart Studio, then hard-refresh the browser once. No story or render files changed.')
