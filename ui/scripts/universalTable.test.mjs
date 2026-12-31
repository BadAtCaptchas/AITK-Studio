import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import test from 'node:test';
import ts from 'typescript';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { ArrowDown, ArrowUp, ChevronsUpDown } from 'lucide-react';

const require = createRequire(import.meta.url);
const source = ts.transpileModule(fs.readFileSync(new URL('../src/components/UniversalTable.tsx', import.meta.url), 'utf8'), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true },
}).outputText;
const loadedModule = { exports: {} };
new Function('require', 'module', 'exports', source)(name => {
  if (name === './Loading') return () => null;
  if (name === '@/components/OperatorPrimitives') return { PageNotice: () => null };
  if (name === 'lucide-react') return { ArrowDown, ArrowUp, ChevronsUpDown };
  if (name === '@/utils/tableSort') return require('../dist/src/utils/tableSort.js');
  return require(name);
}, loadedModule, loadedModule.exports);
const UniversalTable = loadedModule.exports.default;

function renderTable(rows, options = {}) {
  // The table uses real React hooks now. Capture its element tree during a
  // React-managed render instead of calling a hooked component outside React.
  let tree;
  function Probe() {
    tree = UniversalTable({
      rows, columns: [{ key: 'name', title: 'Name', sortValue: row => row.name }],
      isLoading: false, ...options,
    });
    return tree;
  }
  const html = renderToStaticMarkup(createElement(Probe));
  const keys = tree.props.children.props.children.props.children[1].props.children.map(row => row.key);
  return { keys, html };
}
function rowKeys(rows) {
  return renderTable(rows).keys;
}

test('deleting or reordering rows keeps React identity attached to the record ID', () => {
  const rows = [{ id: 0, name: 'First' }, { id: 'second', name: 'Second' }, { id: 'third', name: 'Third' }];
  const original = rowKeys(rows);
  assert.deepEqual(rowKeys(rows.slice(1)), original.slice(1));
  assert.deepEqual(rowKeys([rows[2], rows[0]]), [original[2], original[0]]);
  assert.deepEqual(rowKeys([{ name: 'No ID' }]), ['0']);
});

test('sortable rows retain IDs and disabled sorting preserves queue order', () => {
  const rows = [{ id: 'b', name: 'Beta' }, { id: 'a', name: 'Alpha' }, { id: 'unknown', name: null }];
  const sorted = renderTable(rows, { sortable: true, defaultSort: { key: 'name', direction: 'asc' } });
  assert.deepEqual(sorted.keys, ['a', 'b', 'unknown']);
  assert.match(sorted.html, /aria-sort="ascending"/);
  assert.deepEqual(renderTable(rows, { sortable: false, defaultSort: { key: 'name', direction: 'asc' } }).keys, ['b', 'a', 'unknown']);
  assert.deepEqual(rows.map(row => row.id), ['b', 'a', 'unknown']);
});
