const view = document.querySelector('#rollback-review');
const status = document.querySelector('#rollback-status');
const patchSelect = document.querySelector('#rollback-patch');
const result = document.querySelector('#rollback-evidence');
const retry = document.querySelector('#retry-rollback');
const methods = {
  synapse_paths: 'Synapse · signed paths',
  relate_application: 'Relate · application evidence',
  activation_margin: 'Activation and logit margin',
  direct_attribution: 'Direct attribution only',
};
let report;
let loading = false;

function element(tag, content) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  return node;
}

function table(title, headers, rows) {
  const region = element('div');
  region.className = 'rollback-table';
  region.setAttribute('role', 'region');
  region.setAttribute('aria-label', title);
  region.tabIndex = 0;
  const grid = element('table');
  const headings = element('tr');
  const body = element('tbody');
  for (const header of headers) {
    const cell = element('th', header);
    cell.scope = 'col';
    headings.append(cell);
  }
  for (const row of rows) {
    const cells = element('tr');
    for (const [index, value] of row.entries()) {
      const cell = element(index ? 'td' : 'th', value);
      if (!index) cell.scope = 'row';
      cells.append(cell);
    }
    body.append(cells);
  }
  const head = element('thead');
  head.append(headings);
  grid.append(head, body);
  region.append(grid);
  return region;
}

function showPatch() {
  const patch = report.patches[Number(patchSelect.value)];
  if (!patch) return;
  const fixture = report.source === 'synthetic_cpu_network';
  const scoreRows = Object.entries(methods).map(([method, label]) => {
    const row = [label, patch.choices[method]];
    const scores = patch.scores?.[method];
    if (scores) {
      row.push(`${scores.repairs_retained}/${scores.full_repairs}`,
        `${scores.regressions_restored}/${scores.full_regressions}`,
        fixture ? scores.remaining_or_new_regressions : scores.new_collateral_vs_full);
    }
    return row;
  });
  const headers = ['Method', 'Component removed'];
  if (patch.scores) headers.push('Repairs kept', 'Regressions restored', fixture ? 'Remaining or new errors' : 'New collateral errors');
  const children = [element('h2', 'Locked removals'), table('Rollback methods', headers, scoreRows),
    element('h2', 'Paths behind the Synapse choice')];

  if (patch.witnesses.length) {
    const paths = patch.witnesses.map(row => [row.case_id, row.cohort,
      row.path.map(part => part === row.case_id ? 'Output margin' : part.split('/').at(-1)).join(' → '),
      new Intl.NumberFormat('en', { maximumSignificantDigits: 3, signDisplay: 'exceptZero' }).format(row.effect)]);
    children.push(table('Signed Relate paths', [fixture ? 'Discovery case' : 'Validation case', 'Cohort', 'Path', 'Signed effect'], paths));
  } else {
    children.push(element('p', 'The selected component has no nonzero multi-step paths in this report.'));
  }
  if (patch.cases.length) {
    children.push(element('h2', 'Replay outputs'), table('Model outputs after rollback',
      ['Case', 'Cohort', 'Unedited', 'Full patch', 'Synapse rollback'],
      patch.cases.map(row => [row.label, row.cohort, ...row.outputs])));
  }
  result.replaceChildren(...children);
}

async function loadReport() {
  if (!view.open || report || loading) return;
  loading = true;
  retry.hidden = true;
  status.textContent = 'Loading rollback evidence…';
  try {
    const response = await fetch('/api/v2/rollback');
    if (!response.ok) throw new Error('Rollback report unavailable');
    const data = await response.json();
    const excluded = Object.keys(data.excluded).length;
    if (data.source === 'synthetic_cpu_network') {
      const cases = data.patches.reduce((count, patch) => count + patch.cases.length, 0);
      status.textContent = `Synthetic CPU fixture · ${cases} holdout cases. The application control has no prior component-removal trials.`;
    } else if (data.split === 'test') {
      status.textContent = `${data.model} · RAVEL test · ${data.patches.length} evaluated patches · ${excluded} excluded · one removal per method and patch.`;
      const comparison = data.comparison?.relate_application;
      if (comparison) {
        const outcomes = {
          synapse_ahead: ` Synapse restored ${comparison.regressions_restored_delta} more regressions than the application control while preserving repairs.`,
          control_ahead: ' The application control performed better on the measured cohorts.',
          insufficient_test_cohorts: ' The test run lacked a repair or regression cohort.',
          tie_or_tradeoff: ' The measured outcomes show a tie or a trade-off with the application control.',
        };
        status.textContent += outcomes[comparison.outcome] ?? '';
      }
    } else {
      status.textContent = `${data.model} · selections locked on validation · ${excluded} excluded. Test results are pending.`;
    }
    for (const [index, patch] of data.patches.entries()) {
      const option = element('option', patch.name);
      option.value = String(index);
      patchSelect.append(option);
    }
    report = data;
    if (data.patches.length) {
      document.querySelector('#rollback-data').hidden = false;
      showPatch();
    } else {
      const reasons = Object.entries(data.excluded).map(([name, reason]) => `${name}: ${reason}`);
      status.textContent += ` No patch qualified. ${reasons.join('. ')}`;
    }
  } catch {
    status.textContent = 'Rollback evidence is unavailable.';
    retry.hidden = false;
  } finally {
    loading = false;
  }
}

document.querySelector('#open-rollback').addEventListener('click', () => { view.open = true; });
view.addEventListener('toggle', loadReport);
retry.addEventListener('click', loadReport);
patchSelect.addEventListener('change', showPatch);
if (location.hash === '#rollback-review') view.open = true;
