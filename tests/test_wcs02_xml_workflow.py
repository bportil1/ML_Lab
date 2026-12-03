"""WCS-02 browser transport tests; no network or Flask dependency required.

The browser receives fixture responses with the real workflow envelope. This
checks client navigation and requests, not server-side scientific correctness.
"""
from pathlib import Path
import json
import shutil
from urllib.parse import parse_qs, urlsplit

import pytest

UI = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui'
ROOT = 'http://127.0.0.1:8791'
ROUTES = ['/mount/xml', '/mount/inventory', '/mount/review', '/mount/recipe', '/mount/export', '/mount/provenance']
STAGES = ['xml_workbench', 'xml_collection_inventory', 'xml_collection_review', 'xml_collection_recipe', 'xml_collection_export', 'xml_collection_provenance']


def page_html(stage, content, *, scope='project-a', instance='instance-a'):
    return f'''<!doctype html><html><head><title>{STAGES[stage]}</title>
<script defer src="/assets/workflow.js"></script></head>
<body data-workspace-scope="{scope}"><header id="persistent">Header</header>
<main id="mlwb-main" tabindex="-1"><div data-xml-workflow data-instance="{instance}"
data-stage="{STAGES[stage]}" data-routes='{json.dumps(ROUTES)}' data-viewer-url="/assets/viewer.js"></div>
{content}</main></body></html>'''


REVIEW = '''<form method="post" data-xml-workflow-draft action="/mount/recipe">
<input name="directory" value="/xml"><input type="checkbox" name="selected" value="a.xml" checked>
<input type="checkbox" name="selected" value="b.xml" checked><button name="mode" value="inspect">Configure</button></form>'''
RECIPE = '''<form method="post" data-xml-workflow-draft action="/mount/recipe">
<input name="directory" value="/xml"><input type="hidden" name="selected" value="a.xml"><input type="hidden" name="selected" value="b.xml">
<input name="record_root" value="/root"><input type="checkbox" name="field" value="x" checked>
<input type="checkbox" name="field" value="y" checked><input name="strategy::/root/x" value="keep_nested">
<button name="mode" value="validate">Validate</button><input type="hidden" name="recipe_json" value="{}">
<p data-xml-recipe-dirty hidden>Revalidate</p><button data-xml-validated-preview name="mode" value="preview" formaction="/mount/export">Preview</button></form>'''
EXPORT = '''<form method="post" data-xml-workflow-draft action="/mount/export">
<textarea name="recipe_json">{}</textarea><input name="output" value="a.csv"><input type="checkbox" name="confirm" value="1">
<input type="checkbox" name="overwrite" value="1"><button name="mode" value="preview">Preview again</button>
<button name="mode" value="export">Generate</button></form><a href="/other-tab">Feature Profiling</a>'''
HOME = '''<form method="post" data-xml-workflow-draft action="/mount/review"><input name="directory"><button>Review</button></form>'''


@pytest.fixture
def browser_page():
    api = pytest.importorskip('playwright.sync_api')
    exe = shutil.which('chromium') or shutil.which('chromium-browser')
    if not exe:
        pytest.skip('local Chromium unavailable')
    with api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe, args=['--no-sandbox'])
        try:
            page = browser.new_page()
            # A managed runner may prohibit even intercepted loopback URLs.
            page.route(ROOT+'/probe', lambda route: route.fulfill(body='ready'))
            try:
                page.goto(ROOT+'/probe')
            except api.Error as exc:
                if 'ERR_BLOCKED_BY_ADMINISTRATOR' in str(exc):
                    pytest.skip('browser policy blocks local fixture navigation')
                raise
            page.unroute(ROOT+'/probe')
            yield page
        finally:
            browser.close()


def install_routes(page):
    requests = []
    state = {'failure': None, 'instance': 'instance-a'}
    def handle(route):
        req = route.request
        path = urlsplit(req.url).path
        if path == '/assets/workflow.js':
            route.fulfill(content_type='application/javascript', body=(UI/'static/ml_lab_xml_workflow.js').read_text()); return
        if path == '/other-tab':
            route.fulfill(content_type='text/html', body='<a href="/mount/xml">XML Data</a>'); return
        stage = ROUTES.index(path)
        fields = parse_qs(req.post_data or '', keep_blank_values=True)
        if req.method == 'POST':
            requests.append((stage, fields))
        if req.method == 'POST' and state['failure']:
            code = state['failure']
            content = page_html(stage, '<div class="data-alert">Recipe rejected</div>') if code == 400 else '<h1>Internal error</h1>'
            route.fulfill(status=code, content_type='text/html', body=content); return
        content = {0: HOME, 2: REVIEW, 3: RECIPE, 4: EXPORT}.get(stage, '')
        if fields.get('mode') == ['export']:
            content += '<p id="written">Export complete</p>'
        route.fulfill(content_type='text/html', body=page_html(stage, content, instance=state['instance']))
    page.route(ROOT+'/**', handle)
    return requests, state


def test_collection_flow_without_document_reload_and_readonly_resume(browser_page):
    page = browser_page
    requests, state = install_routes(page)
    page.goto(ROOT+ROUTES[2]); page.evaluate('window.documentSentinel = 42')
    page.get_by_text('Configure', exact=True).click()
    page.wait_for_url(ROOT+ROUTES[3]); assert page.evaluate('window.documentSentinel') == 42
    assert requests[-1][1]['selected'] == ['a.xml','b.xml']
    page.locator('[name="field"][value="y"]').uncheck()
    assert page.get_by_text('Preview', exact=True).is_disabled()
    page.get_by_text('Validate', exact=True).click()
    page.wait_for_function("document.querySelector('[data-xml-validated-preview]')?.disabled === false && !document.querySelector('main').hasAttribute('aria-busy')")
    assert requests[-1][1]['field'] == ['x']
    page.get_by_text('Preview', exact=True).click(); page.wait_for_url(ROOT+ROUTES[4])
    assert requests[-1][1]['mode'] == ['preview']
    assert page.evaluate('window.documentSentinel') == 42
    page.locator('[name="output"]').fill('chosen.csv')
    page.locator('[name="confirm"]').check(); page.locator('[name="overwrite"]').check()
    page.get_by_text('Generate', exact=True).click(); page.locator('#written').wait_for()
    assert sum(f.get('mode') == ['export'] for _, f in requests) == 1
    page.go_back(); page.wait_for_function("!document.querySelector('#written')")
    assert page.locator('[name="output"]').input_value() == 'chosen.csv'
    page.get_by_text('Feature Profiling').click(); page.get_by_text('XML Data').click()
    page.get_by_text('Resume XML collection draft (revalidate)').click()
    page.wait_for_url(ROOT+ROUTES[4])
    assert requests[-1][1]['mode'] == ['preview']
    assert 'confirm' not in requests[-1][1] and 'overwrite' not in requests[-1][1]
    assert requests[-1][1]['output'] == ['chosen.csv']
    assert sum(f.get('mode') == ['export'] for _, f in requests) == 1


def test_errors_preserve_inputs_and_instance_isolation(browser_page):
    page = browser_page
    requests, state = install_routes(page)
    page.goto(ROOT+ROUTES[3]); page.locator('[name="record_root"]').fill('/edited')
    for code in (400,500):
        state['failure'] = code
        page.get_by_text('Validate', exact=True).click()
        page.locator('.mlwb-xml-operation-status[role="alert"]').wait_for()
        assert page.locator('[name="record_root"]').input_value() == '/edited'
    state['failure'] = None
    page.goto(ROOT+'/other-tab'); state['instance'] = 'instance-b'
    page.goto(ROOT+ROUTES[0]); assert page.get_by_text('Resume XML collection draft (revalidate)').count() == 0


def test_template_wiring_and_instance_scope():
    from jinja2 import Environment, FileSystemLoader
    from types import SimpleNamespace
    env = Environment(loader=FileSystemLoader(UI/'templates'), autoescape=True)
    html = env.get_template('ml_lab_ui/xml_workbench.html').render(
        request=SimpleNamespace(blueprint='ml', endpoint='ml.xml_workbench', args={}),
        url_for=lambda ep, **kw: '/mounted/'+ep.rsplit('.',1)[-1], workspace_scope='project-a',
        workspace_tools=[], version='test', xml_workflow_instance='instance-a')
    assert 'data-instance="instance-a"' in html
    assert 'data-xml-workflow-draft' in html
    assert '/mounted/xml_collection_recipe' in html
    assert 'data-stage="xml_workbench"' in html
