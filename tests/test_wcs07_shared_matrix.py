"""WCS-07: actual browser cascade, geometry and dynamic matrix integration."""
import json
import re
from pathlib import Path

import pytest

from test_wcs05_collapsible_sections import page  # local Chromium fixture
from test_wcs06_feature_profiling import _report, _render_page
from ml_lab.data.feature_dependency import dependency_matrix

STATIC = Path(__file__).resolve().parents[1] / 'src/ml_lab/ui/static'


@pytest.fixture
def shared_css():
    shared = pytest.importorskip('pah_shared')
    try:
        return shared.static_asset('readonly_matrix.css').read_text()
    except (ValueError, OSError):
        pytest.skip('install standalone PAH_Shared WCS-07 before testing shared CSS')


def install_readonly_matrix(page):
    shared = pytest.importorskip('pah_shared')
    code = shared.static_asset('readonly_matrix.mjs').read_text()
    page.evaluate("""code=>{document.querySelector('[data-mlwb-information-network]').dataset.sharedMatrixUrl=URL.createObjectURL(new Blob([code],{type:'text/javascript'}));}""", code)


def styles(page, css):
    for name in ('ml_lab.css','pah-module-theme.css','ml_lab_pah_compat.css',
                 'ml_lab_workbench.css','ml_lab_pypique_visual.css',
                 'ml_lab_pypique_sidebar.css','ml_lab_collapsible.css',
                 'ml_lab_structured_network.css'):
        page.add_style_tag(content=(STATIC/name).read_text())
    page.add_style_tag(content=css)
    page.add_script_tag(content=(STATIC/'ml_lab_tables.js').read_text())


CONTRAST = r'''() => {
  const luminance = rgb => rgb.match(/[\d.]+/g).slice(0,3).map(Number).map(x=>x/255)
    .map(x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4)
    .reduce((sum,c,i)=>sum+c*[.2126,.7152,.0722][i],0);
  return [...document.querySelectorAll('.pah-matrix-value')].map(el=>{
    const style=getComputedStyle(el), bg=getComputedStyle(el.parentElement).backgroundColor;
    const l=[luminance(style.color),luminance(style.backgroundColor)].sort((a,b)=>a-b);
    return {ratio:(l[1]+.05)/(l[0]+.05), fillMatches:style.backgroundColor===bg,
            foreground:style.color,background:style.backgroundColor,filter:style.filter};
  });
}'''


def assert_contrast(page):
    readings = page.evaluate(CONTRAST)
    assert readings
    assert all(x['ratio'] >= 4.5 and x['fillMatches'] and x['filter']=='none' for x in readings), readings[:12]


def assert_geometry(page):
    geometry = page.evaluate('''() => {
      const wrap=document.querySelector('.pah-readonly-matrix-scroll'),
        table=wrap.querySelector('table'), corner=table.tHead.rows[0].cells[0],
        row=table.tBodies[0].rows[0].cells[0], header=table.tHead.rows[0].cells[2];
      wrap.scrollLeft=90; wrap.scrollTop=100;
      const w=wrap.getBoundingClientRect(), c=corner.getBoundingClientRect(),
        r=row.getBoundingClientRect(), h=header.getBoundingClientRect();
      const labels=[...table.querySelectorAll('th .pah-matrix-label')];
      return {horizontal:wrap.scrollWidth>wrap.clientWidth,vertical:wrap.scrollHeight>wrap.clientHeight,
        left:Math.abs(c.left-w.left)<3&&Math.abs(r.left-w.left)<3,
        top:Math.abs(c.top-w.top)<3&&Math.abs(h.top-w.top)<3,
        labels:labels.every(l=>l.getBoundingClientRect().right<=l.parentElement.getBoundingClientRect().right+1 && l.getBoundingClientRect().width<240),
        full:labels.filter(l=>l.parentElement.title).every(l=>l.textContent===l.parentElement.title),
        passive:table.dataset.mlwbGridReady==='passive'&&!table.classList.contains('mlwb-grid')};
    }''')
    assert all(geometry.values()), geometry


def test_feature_matrix_real_template_contrast_and_geometry(page, shared_css, tmp_path):
    report, sha = _report(tmp_path, selected='/root/path/x', left='/root/path/x',right='y')
    # Complete long-label matrix with all palette states (including zero and null).
    names = [f'/root/level{i}/' + 'unbroken_segment_'*12 for i in range(24)]
    columns = [{'name': n, 'relationship_eligible': True} for n in names]
    vals = [0.0,.1,.4,.7,1.0,-.1,-.4,-.7,-1.0,None]
    rel = [{'left':a,'right':b,'pair_count':40,'pearson':vals[(i+j)%len(vals)]}
           for i,a in enumerate(names) for j,b in enumerate(names) if j>i]
    report['matrix'] = dependency_matrix(rel,columns,metric='pearson')
    html = re.sub(r'<script[^>]*src="[^"]*"[^>]*></script>|<link[^>]*rel="stylesheet"[^>]*>', '', _render_page(report,sha))
    page.set_viewport_size({'width':1000,'height':700})
    page.set_content(html)
    styles(page,shared_css)
    assert page.locator('.pah-readonly-matrix td').count()==24*24
    for theme in ('light','dark'):
        page.emulate_media(color_scheme=theme)
        assert_contrast(page)
        assert_geometry(page)
    # A selected/focused strongest association must retain the same palette.
    link=page.locator('.pah-readonly-matrix td[data-strength="4"] a').first
    link.evaluate('(el)=>el.setAttribute("aria-current","true")')
    link.focus()
    assert_contrast(page)


def test_dynamic_information_matrix_and_slash_pair_identity(page, shared_css):
    # Actual controller with a synthetic response; no Flask or graph import needed.
    names=['/long/'+('unbroken_segment_'*18)+str(i) for i in range(24)]
    ids=['a/b','c','a','b/c']+[f'node{i}' for i in range(20)]
    nodes=[{'id':id,'variable_id':name,'entropy_bits':None if i==1 else 1.2,'support':40}
           for i,(id,name) in enumerate(zip(ids,names))]
    pairs=[{'source_id':ids[i],'target_id':ids[j],'id':f'p{i}-{j}',
            'value_bits':.123 if (i,j)==(0,1) else .987 if (i,j)==(2,3) else [0,.1,.4,.7,1,None][(i+j)%6],
            'support':40,'status':'ok'} for i in range(24) for j in range(i+1,24)]
    report={'nodes':nodes,'pairs':pairs,'support':{'total_variables':24,'pairs_requested':len(pairs),'pairs_measured':len(pairs),'aligned_rows':40},'metric':'MI','source_digest':'0'*64,'joint_dependency':{'status':'unavailable','reason':'fixture'}}
    data={'report':report,'source_revision':'revision','view':{'source_revision':'revision','edges':[]}}
    fields=''.join(f'<input data-network-{n} value="{v}">' for n,v in [('bins','{}'),('variables',''),('conditioning',''),('missing','complete_case'),('min-samples','2'),('min-stratum','2'),('threshold','0')])
    actions=''.join(f'<button data-network-action="{n}">{n}</button>' for n in ('compute','fit','overview','clear','export'))
    others=''.join(f'<div data-network-{n}></div>' for n in ('surface','graph-controls','inspector','status','summary','metadata'))
    page.set_viewport_size({'width':1000,'height':700})
    page.set_content(f'<body class="mlwb-page"><div data-mlwb-information-network data-revision="revision" data-network-url="/fixture">{fields}{actions}{others}<div data-network-results hidden><div class="pah-readonly-matrix-scroll"><table class="pah-readonly-matrix" data-network-matrix data-mlwb-grid-passive="true"></table></div></div></div></body>')
    styles(page,shared_css)
    page.evaluate('(data)=>{window.fetch=async()=>new Response(JSON.stringify(data),{status:200})}',data)
    install_readonly_matrix(page)
    page.add_script_tag(content=(STATIC/'ml_lab_structured_network.js').read_text())
    page.locator('[data-network-action=compute]').click()
    page.wait_for_function('document.querySelectorAll("[data-network-matrix] td").length===576')
    cells=page.locator('[data-network-matrix] tbody tr')
    assert cells.nth(0).locator('td').nth(1).inner_text()=='0.123'
    assert cells.nth(2).locator('td').nth(3).inner_text()=='0.987'
    assert cells.nth(1).locator('td').nth(1).inner_text()=='—'
    assert cells.nth(0).locator('td').nth(0).get_attribute('data-matrix-state')=='diagonal'
    assert_contrast(page)
    assert_geometry(page)
    page.locator('.pah-readonly-matrix-scroll').evaluate('(el)=>{el.scrollTop=0;el.scrollLeft=0}')
    cells.nth(0).locator('td').nth(1).locator('button').click()
    assert json.loads(page.locator('[data-network-inspector]').inner_text())['id']=='p0-1'
    assert_contrast(page)


def test_mounted_shared_asset_allowlist(tmp_path, shared_css):
    flask=pytest.importorskip('flask')
    from ml_lab.ui import create_ui_blueprint
    app=flask.Flask(__name__)
    app.register_blueprint(create_ui_blueprint(name='wcs07',experiment_project_root=tmp_path),url_prefix='/ml')
    client=app.test_client()
    response=client.get('/ml/pah-shared/readonly_matrix.css')
    assert response.status_code==200 and response.mimetype=='text/css'
    assert response.get_data(as_text=True)==shared_css
    assert response.headers['Cache-Control']=='private, no-store'
    module=client.get('/ml/pah-shared/readonly_matrix.mjs')
    assert module.status_code==200 and module.mimetype=='text/javascript'
    from pah_shared import static_asset
    assert module.get_data()==static_asset('readonly_matrix.mjs').read_bytes()
    assert module.headers['Cache-Control']=='private, no-store'
    assert client.get('/ml/pah-shared/unknown.css').status_code==404
