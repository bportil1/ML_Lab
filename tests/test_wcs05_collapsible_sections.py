"""WCS-05 presentation contract and real local Chromium DOM fixtures.

Inline fixtures deliberately need neither a network server nor Flask. Mounted
UI acceptance remains a separate check. The storage shim permits deterministic
browser tests on opaque about:blank origins, including denied-storage behavior.
"""
from pathlib import Path
import re
import shutil

import pytest
from jinja2 import Environment, FileSystemLoader

UI = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui'
TEMPLATES = UI / 'templates' / 'ml_lab_ui'
SCRIPT = UI / 'static' / 'ml_lab_collapsible.js'
CSS = UI / 'static' / 'ml_lab_collapsible.css'


def test_static_fold_keys_and_template_syntax():
    env = Environment(loader=FileSystemLoader(UI / 'templates'))
    keys = []
    for template in TEMPLATES.glob('*.html'):
        env.get_template('ml_lab_ui/' + template.name)
        keys.extend(re.findall(r'data-mlwb-(?:fold|disclosure)="([\w.-]+)"', template.read_text()))
    assert len(keys) == len(set(keys))
    for name in ('data', 'xml_collection_recipe', 'xml_collection_export',
                 'workbench_feature_profiling', 'workbench_representation',
                 'workbench_comparison', 'workbench_structured', 'workbench_general_ml_tools'):
        assert any(k.startswith(name + '.panel.') for k in keys)
    base = (TEMPLATES / 'base.html').read_text()
    assert 'ml_lab_collapsible.js' in base and 'ml_lab_collapsible.css' in base
    assert 'data-mlwb-fold-instance' in base and 'data-mlwb-fold-mount' in base
    assert 'data-mlwb-fold-nav="tools"' in base
    assert 'role="alert"' in (TEMPLATES / 'workbench_structured.html').read_text()


@pytest.fixture
def page():
    api = pytest.importorskip('playwright.sync_api')
    exe = shutil.which('chromium') or shutil.which('chromium-browser')
    if not exe:
        pytest.skip('local Chromium unavailable')
    with api.sync_playwright() as p:
        try:
            browser = p.chromium.launch(executable_path=exe, args=['--no-sandbox','--disable-dev-shm-usage'])
        except api.Error as exc:
            pytest.skip(f'local Chromium launch unavailable: {exc}')
        try:
            yield browser.new_page()
        finally:
            browser.close()


CONTENT = '''<div class="mlwb-sidebar-title">Tools</div>
<nav aria-label="Workflow" data-mlwb-fold-nav="tools"><div class="active"><a aria-current="page" href="#settings">Data</a></div><div><a href="#other">Comparison</a></div></nav>
<main id="mlwb-main"><form id="recipe"><section class="panel" data-mlwb-fold="recipe.settings" id="settings"><h2>Settings</h2>
<input id="field" name="field" required value="initial"><input id="selected" name="selected" type="checkbox" checked>
<div id="graph"><svg><circle cx="3" cy="4" r="2"/></svg></div>
<section data-mlwb-fold="recipe.nested" id="nested"><h3>Nested settings</h3><input id="nested-field" value="keep"></section>
<details data-mlwb-disclosure="recipe.diag"><summary>Diagnostics</summary><pre>full report</pre></details>
<p id="status" role="status">Ready</p><p id="alert" role="alert" hidden></p>
<div hidden id="future-result">Not ready</div></section>
<button id="submit" type="submit">Validate</button></form></main>'''


def load(page, *, instance='one', mount='/ml', scope='project-a', content=CONTENT, persisted=None, denied=False):
    page.set_content(f'<body class="mlwb-page" data-workspace-scope="{scope}" data-mlwb-fold-instance="{instance}" data-mlwb-fold-mount="{mount}">{content}</body>')
    page.add_style_tag(content=CSS.read_text())
    # about:blank cannot use native sessionStorage. No application behavior is mocked.
    page.evaluate('''({persisted, denied}) => {
        window.testStorage = new Map(persisted || []);
        Object.defineProperty(window, 'sessionStorage', {configurable:true, get(){
            if(denied) throw new Error('storage unavailable');
            return {getItem:k=>testStorage.get(k)??null, setItem:(k,v)=>testStorage.set(k,v)};
        }});
        window.submissions=0; document.addEventListener('submit', e=>{e.preventDefault(); window.submissions++});
    }''', {'persisted': persisted, 'denied': denied})
    page.add_script_tag(content=SCRIPT.read_text())


def test_collapse_preserves_inputs_graph_and_status(page):
    load(page)
    toggle = page.get_by_role('button', name='Collapse Settings', exact=True)
    page.locator('#field').fill('edited')
    page.locator('#selected').uncheck()
    page.evaluate('window.originalGraph=document.querySelector("#graph"); window.originalField=document.querySelector("#field")')
    toggle.focus(); toggle.press('Enter')
    assert not page.locator('#field').is_visible()
    assert page.get_by_role('button', name='Expand Settings', exact=True).get_attribute('aria-expanded') == 'false'
    assert page.locator('#settings > [data-mlwb-fold-notices]').inner_text() == 'Ready'
    page.evaluate('document.querySelector("#status").textContent="Still computing"; const a=document.querySelector("#alert"); a.hidden=false; a.textContent="Source changed"')
    page.wait_for_function('document.querySelector("#settings > [data-mlwb-fold-notices]").textContent.includes("Source changed")')
    assert 'Still computing' in page.locator('#settings > [data-mlwb-fold-notices]').inner_text()
    page.get_by_role('button', name='Expand Settings', exact=True).press('Space')
    assert page.locator('#field').input_value() == 'edited'
    assert not page.locator('#selected').is_checked()
    assert not page.locator('#future-result').is_visible()
    assert page.evaluate('originalGraph===document.querySelector("#graph") && originalField===document.querySelector("#field") && submissions===0')
    assert page.locator('#alert').is_visible()


def test_navigation_and_xml_view_replacement(page):
    load(page)
    page.get_by_role('button', name='Collapse Workflow').click()
    assert page.get_by_role('link', name='Data').is_visible()
    assert not page.get_by_role('link', name='Comparison').is_visible()
    page.locator('summary').click()
    page.get_by_role('button', name='Collapse Nested settings').click()
    page.get_by_role('button', name='Collapse Settings', exact=True).click()
    # Emulate WCS-02 replacement and historical DOM restoration.
    page.evaluate('''() => {
      window.savedMain = document.querySelector('#mlwb-main');
      window.fresh = savedMain.cloneNode(true);
      // Server response arrives without enhancement-generated nodes/attributes.
      fresh.querySelectorAll('.mlwb-fold-toggle,[data-mlwb-fold-notices]').forEach(n=>n.remove());
      fresh.querySelectorAll('[data-mlwb-folded],[data-mlwb-fold-head]').forEach(n=>{n.removeAttribute('data-mlwb-folded');n.removeAttribute('data-mlwb-fold-head')});
      fresh.querySelector('details').open=false;
      savedMain.replaceWith(fresh); document.dispatchEvent(new Event('mlwb:xml-view'));
    }''')
    assert page.locator('#settings').get_attribute('data-mlwb-folded') is not None
    page.get_by_role('button', name='Expand Settings', exact=True).click()
    assert page.locator('#nested').get_attribute('data-mlwb-folded') is not None
    assert page.locator('details').get_attribute('open') is not None
    page.evaluate('fresh.replaceWith(savedMain); document.dispatchEvent(new Event("mlwb:xml-view"))')
    assert page.locator('#settings').get_attribute('data-mlwb-folded') is None
    assert page.locator('#settings > h2 > button').count() == 1
    assert page.locator('#nested').get_attribute('data-mlwb-folded') is not None


def test_preference_scope_and_denied_storage(page):
    load(page)
    page.get_by_role('button', name='Collapse Settings', exact=True).click()
    persisted = page.evaluate('[...testStorage]')
    load(page, persisted=persisted)
    assert page.locator('#settings').get_attribute('data-mlwb-folded') is not None
    for kw in ({'scope':'project-b'}, {'instance':'two'}, {'mount':'/other'}):
        load(page, persisted=persisted, **kw)
        assert page.locator('#settings').get_attribute('data-mlwb-folded') is None
    load(page, denied=True)
    page.get_by_role('button', name='Collapse Settings', exact=True).click()
    page.get_by_role('button', name='Expand Settings', exact=True).click()
    assert page.locator('#field').is_visible()


def test_invalid_field_reopens_collapsed_ancestors(page):
    load(page)
    page.locator('#field').fill('')
    page.get_by_role('button', name='Collapse Settings', exact=True).click()
    page.locator('#submit').click()
    assert page.locator('#field').is_visible()
    assert page.evaluate('submissions') == 0
    assert page.locator('#field').evaluate('(el)=>document.activeElement===el')


def test_live_heading_keeps_toggle_when_controller_updates(page):
    load(page, content='<section data-mlwb-fold="run" data-mlwb-fold-label="Run progress"><h2 role="status" id="stage">Starting</h2><p>Details</p></section>')
    page.get_by_role('button', name='Collapse Run progress').click()
    page.evaluate('document.querySelector("#stage").textContent="Complete"')
    page.wait_for_function('document.querySelector("[data-mlwb-fold-notices]").textContent==="Complete"')
    page.get_by_role('button', name='Expand Run progress').click()
    assert page.locator('#stage').inner_text() == 'Complete'
