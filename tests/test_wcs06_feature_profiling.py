"""WCS-06: complete contextual statistics and in-place inspection contracts."""
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode

import pandas as pd
import pytest
from jinja2 import Environment, FileSystemLoader

from ml_lab.data.feature_dependency import dependency_matrix
from ml_lab.data.feature_explorer import _categories, _histogram, _pair_preview, explore_features
from ml_lab.data.intake import inspect_file

UI = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui'
ENV = Environment(loader=FileSystemLoader(UI / 'templates'), autoescape=True)


def test_contextual_views_cover_complete_populations():
    n = 10001
    frame = pd.DataFrame({'x': range(n), 'y': range(n, 2*n),
                          'category': [f'g{i % 37}' for i in range(n)],
                          'other': [f'q{i % 23}' for i in range(n)]})
    frame.loc[0, 'x'] = None
    frame.loc[1, 'category'] = None
    distribution = _categories(frame['category'])
    assert len(distribution['bins']) == 37
    assert sum(b['count'] for b in distribution['bins']) == n-1
    assert sum(b['count'] for b in _histogram(frame['x'])['bins']) == n-1
    scatter = _pair_preview(frame, 'x', 'y', {'x':'continuous','y':'continuous'})
    assert scatter['count'] == len(scatter['points']) == n-1
    assert not scatter['sampled']
    groups = _pair_preview(frame, 'category','x', {'category':'discrete','x':'continuous'})
    assert len(groups['groups']) == 37
    assert sum(g['count'] for g in groups['groups']) == n-2
    cross = _pair_preview(frame, 'category','other', {'category':'discrete','other':'discrete'})
    assert cross['encoding'] == 'sparse_nonzero@1'
    assert len(cross['x_categories']) == 37 and len(cross['y_categories']) == 23
    assert sum(e['count'] for e in cross['entries']) == n-1
    assert not cross['truncated']


def test_matrix_includes_eligible_features_without_valid_pair_estimates():
    columns = [{'name': f'v{i}', 'relationship_eligible': True} for i in range(65)]
    columns.append({'name': 'constant', 'relationship_eligible': False})
    relations = [{'left':'v0','right':'v1','pair_count':10,'pearson':0.0}]
    matrix = dependency_matrix(relations, columns, metric='pearson')
    assert len(matrix['names']) == len(matrix['rows']) == 65
    assert matrix['omitted_count'] == 0
    assert matrix['rows'][0]['cells'][1]['value'] == 0.0
    assert matrix['rows'][0]['cells'][64]['value'] is None
    assert all(len(r['cells']) == 65 for r in matrix['rows'])


def _report(tmp_path, **choices):
    source = tmp_path / 'sample.csv'
    source.write_text('identifier,/root/path/x,y,group\n' + ''.join(
        f'id{i},{i},{(i*3)%17},{"ABC"[i%3]}\n' for i in range(1,41)))
    sha = inspect_file(source).sha256
    report = explore_features(str(source), source_sha256=sha, **choices)
    report['matrix'] = dependency_matrix(report['relationships'], report['columns'])
    report['cache'] = {'status':'computed','stored':True}
    report['profile_key'] = 'test-profile'
    return report, sha


def _render_page(report, sha):
    def url_for(endpoint, **kwargs):
        return '/mounted/' + endpoint.split('.')[-1] + ('?' + urlencode(kwargs) if kwargs else '')
    context = {'status':'ready','instance_id':'instance','generation':1,'experiment_revision':2,
               'active_dataset': {'path':'sample.csv','rows':40,'columns':4,'sha256':sha}}
    return ENV.get_template('ml_lab_ui/workbench_feature_profiling.html').render(
        request=SimpleNamespace(blueprint='ml',endpoint='ml.workbench_feature_profiling',args={},values={}),
        url_for=url_for, workspace_scope='test', workspace_tools=[], version='test',
        context=context, report=report, error=None)


def test_real_template_renders_contextual_actions(tmp_path):
    report, sha = _report(tmp_path, selected='/root/path/x', left='/root/path/x',right='y')
    html = _render_page(report, sha)
    assert 'Single-feature distribution</h2>' not in html
    assert 'Pairwise feature explorer</h2>' not in html
    assert 'name="matrix_limit"' not in html
    assert 'data-feature-select="/root/path/x"' in html
    assert 'data-feature-left="/root/path/x"' in html
    assert 'MI (nats)' in html and 'Download complete profile JSON' in html
    assert 'data-feature-filter-name' in html
    fragment = ENV.get_template('ml_lab_ui/_feature_inspection.html').render(report=report)
    assert 'Pearson r' in fragment and 'data-feature-detail="feature"' in fragment


def test_browser_contextual_inspection_and_filter(tmp_path):
    # Real Chromium against the rendered Jinja page; the mounted HTTP transport
    # is simulated here, with a separate Flask test below for server behavior.
    import shutil
    api = pytest.importorskip('playwright.sync_api')
    exe = shutil.which('chromium') or shutil.which('chromium-browser')
    if not exe:
        pytest.skip('local Chromium unavailable')
    report, sha = _report(tmp_path, selected='/root/path/x', left='/root/path/x', right='y')
    new, _ = _report(tmp_path, selected='group', left='/root/path/x', right='y')
    pair, _ = _report(tmp_path, selected='group', left='group', right='y')
    template = ENV.get_template('ml_lab_ui/_feature_inspection.html')
    with api.sync_playwright() as p:
        try:
            browser = p.chromium.launch(executable_path=exe, args=['--no-sandbox','--disable-dev-shm-usage'])
        except api.Error as exc:
            pytest.skip(f'local Chromium launch unavailable: {exc}')
        try:
            page = browser.new_page()
            # Drop the external script/style tags; inject exact local sources.
            html = _render_page(report, sha)
            import re
            html = re.sub(r'<(?:script)[^>]*src="[^"]*"[^>]*></script>|<link[^>]*rel="stylesheet"[^>]*>', '', html)
            page.set_content(html.replace('<head>', '<head><base href="http://local.invalid/">'))
            page.add_style_tag(content=(UI/'static/ml_lab_workbench.css').read_text())
            page.evaluate('''({feature,pair,matrix}) => {
              window.calls=[]; window.failNext=false;
              window.fetch=async (url, options) => {
                const payload=JSON.parse(options.body); calls.push(payload);
                if (failNext) return new Response(JSON.stringify({error:'Active dataset changed'}),{status:409});
                if (payload.view==='matrix') return new Response(JSON.stringify(matrix),{status:200});
                return new Response(payload.left==='group'?pair:feature,{status:200});
              };
              window.originalMatrix=document.querySelector('.mlwb-dependency-matrix');
              window.originalTable=document.querySelector('.interactive-table');
              window.originalPair=document.querySelector('[data-feature-detail="pair"]');
            }''', {'feature':template.render(report=new),'pair':template.render(report=pair),
                  'matrix':dependency_matrix(report['relationships'],report['columns'],metric='pearson')})
            page.add_script_tag(content=(UI/'static/ml_lab_feature_profiling.js').read_text())
            page.locator('[data-feature-select="group"]').click()
            page.wait_for_function('document.querySelector("[data-feature-detail=feature] h3").textContent==="group"')
            assert page.evaluate('originalPair===document.querySelector("[data-feature-detail=pair]")')
            assert page.evaluate('calls[0].profile_key') == 'test-profile'
            page.locator('[data-feature-filter] summary').click()
            page.locator('[data-feature-filter-search]').fill('group')
            page.locator('[data-feature-filter-name][value="group"]').uncheck()
            assert page.locator('[data-matrix-row="group"]').is_hidden()
            assert page.locator('[data-matrix-column="group"]').first.is_hidden()
            page.locator('#matrix-metric').select_option('pearson')
            page.locator('[data-feature-metric-form] button').click()
            page.wait_for_function('document.querySelector("[data-feature-workbench]").dataset.metric==="pearson"')
            assert page.locator('[data-matrix-row="group"]').is_hidden()
            assert page.evaluate('calls[1].view') == 'matrix'
            page.locator('[data-feature-filter-all]').click()
            page.locator('[data-feature-left="group"][data-feature-right="y"]').click()
            page.wait_for_function('document.querySelector("[data-feature-detail=pair] h3").textContent==="group × y"')
            assert page.evaluate('originalMatrix===document.querySelector(".mlwb-dependency-matrix") && originalTable===document.querySelector(".interactive-table")')
            assert page.evaluate('calls[2].selected') == 'group'
            page.evaluate('window.failNext=true')
            page.locator('[data-feature-select="y"]').click()
            page.wait_for_function('document.querySelector("[data-feature-status]").textContent.includes("Active dataset changed")')
            assert page.locator('[data-feature-detail="feature"] h3').inner_text() == 'group'
        finally:
            browser.close()


def test_mounted_inspection_and_complete_export(tmp_path):
    flask = pytest.importorskip('flask')
    from ml_lab.ui import create_ui_blueprint
    from ml_lab.experiments import ExperimentStore, select_workbench_dataset
    source = tmp_path/'data.csv'
    source.write_text('x,y,group\n1,3,A\n2,4,B\n3,7,A\n4,9,B\n5,2,A\n')
    app = flask.Flask(__name__)
    app.config['TESTING']=True
    app.register_blueprint(create_ui_blueprint(name='wcs06',experiment_project_root=tmp_path),url_prefix='/ml')
    client=app.test_client()
    instance=client.get('/ml/api/workbench/context').get_json()
    ctx=select_workbench_dataset(ExperimentStore(tmp_path),instance['instance_id'],source,expected_generation=0)
    report=client.get('/ml/workbench/feature-profiling/json').get_json()
    payload={'instance_id':ctx['instance_id'],'generation':str(ctx['generation']),
             'revision':str(ctx['experiment_revision']),'source_sha256':ctx['active_dataset']['sha256'],
             'profile_key':report['profile_key'],'selected':'group','left':'x','right':'y'}
    result=client.post('/ml/workbench/feature-profiling/inspect',json=payload)
    assert result.status_code==200 and b'data-feature-fragment' in result.data
    matrix=client.post('/ml/workbench/feature-profiling/inspect',json={**payload,'view':'matrix','metric':'pearson'}).get_json()
    assert matrix['metric']=='pearson' and matrix['names']==report['matrix']['names']
    exported=client.post('/ml/workbench/feature-profiling/json',json={**payload,'matrix_limit':1}).get_json()
    assert exported['matrix']['names']==report['matrix']['names']
    assert exported['selected']=='group'
    stale=client.post('/ml/workbench/feature-profiling/inspect',json={**payload,'generation':'0'})
    assert stale.status_code==409
