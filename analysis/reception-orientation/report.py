"""Build the standalone Japanese report from the result files and rendered figures."""
import base64
import json
from pathlib import Path

from report_figures import TEXTS

HERE = Path(__file__).resolve().parent
STANCE = HERE.parent / 'squaring-up'
INTERVAL, ADJUSTED, GROUP = 'interval', 'adjusted_difference', 'group'
JA = next(t for t in TEXTS if t.code == 'ja')
CONDITIONS = {
    'facing_0.6_to_0.3s_before': '身体の向きを、ボールに触る0.6秒前から0.3秒前の区間で取る',
    'alternative_contact_time': '以前の分析で選手の動きから求めた、ボールに触った時刻の候補を使う',
    'without_one_touch': 'ワンタッチのパスを除く',
    'passes_only': 'パスで終わった保持だけを使う',
    'forward_within_30_degrees': '前方へのパスと数える角度を30°以内に狭める',
    'forward_within_60_degrees': '前方へのパスと数える角度を60°以内に広げる',
    'nearest_opponent_detected': '最も近い相手守備者の位置が推定で補われていない場面だけを使う',
    'turn_added_to_base': '基準のモデルに、身体の向きと、触る前の1秒間に向きが変わった角度を足して、基準のモデルと比べる',
    'turn_added_to_facing': '身体の向きを入れたモデルに、向きが変わった角度を足して、身体の向きを入れたモデルと比べる',
}
EXCLUSIONS = (
    ('end_type_shot', '保持がシュートで終わった'),
    ('end_type_foul_suffered', '保持がファウルを受けて終わった'),
    ('end_type_clearance', '保持がクリアで終わった'),
    ('end_type_unknown', '保持の終わり方が不明'),
    ('shoulders_missing', 'ボールに触る前の0.3秒間に、両肩の位置データが足りない'),
    ('receiver_not_detected', 'パスを受けた選手の位置が、触る時点で検出されていない'),
    ('received_pass_missing', '受けたパスの距離か角度の記録がない'),
    ('pass_target_missing', '選手が次のパスで狙った味方の位置の記録がない'),
)
FORWARD = 'forward'
CSS = '''
:root{--ink:#0b0b0b;--muted:#52514e;--rule:#dddcd6;--surface:#fcfcfb;--accent:#2a78d6}
*{box-sizing:border-box}
body{margin:0;background:var(--surface);color:var(--ink);font-family:"Hiragino Sans","Noto Sans JP",sans-serif;
line-height:1.85;font-size:16px}
main{max-width:820px;margin:0 auto;padding:56px 20px 96px}
h1{font-size:30px;line-height:1.4;margin:0 0 20px}
h2{font-size:21px;line-height:1.5;margin:72px 0 14px}
p{margin:0 0 16px}
.lede{font-size:18px}
.meta{color:var(--muted);font-size:13px;margin-bottom:40px}
figure{margin:28px 0 30px}
figure img{width:100%;height:auto;display:block}
table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0 26px}
th,td{text-align:left;padding:8px 10px 8px 0;border-bottom:1px solid var(--rule);vertical-align:top}
th{font-weight:600;color:var(--muted);font-size:12.5px}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
ul{padding-left:1.2em;margin:0 0 16px}
li{margin-bottom:6px}
code{font-family:Menlo,monospace;font-size:13px}
.wide{overflow-x:auto}
.wide table{min-width:700px}
.wide td:first-child{min-width:13em}
'''


def image(name):
    data = base64.b64encode((HERE / 'figures' / name).read_bytes()).decode()
    return f'<figure><img alt="" src="data:image/png;base64,{data}"></figure>'


def signed(value):
    return f'{value:+.4f}'.replace('-', '−')


def percent(part, whole):
    return f'{100 * part / whole:.1f}%({part}/{whole}件)'


def share(item):
    return percent(item[FORWARD], item['n'])


def median(item):
    return item['facing_quartiles'][1]


def condition_rows(results):
    rows = []
    for result in results:
        low, high = result[INTERVAL]
        rows.append(
            f"<tr><td>{CONDITIONS[result['label']]}</td><td class=n>{result['n']:,}件</td>"
            f"<td class=n>{signed(result['difference'])}</td><td class=n>{signed(low)} 〜 {signed(high)}</td>"
            f"<td class=n>{result['halves_improved']}/4</td><td class=n>{result['matches_improved']}/2</td>"
            f"<td>{'満たす' if result['supported'] else '満たさない'}</td></tr>")
    return '\n'.join(rows)


def points(value):
    return f'{100 * value:+.1f}'.replace('-', '−')


def stance_image(name):
    data = base64.b64encode((STANCE / 'figures' / name).read_bytes()).decode()
    return f'<figure><img alt="" src="data:image/png;base64,{data}"></figure>'


def squaring_section():
    results = json.loads((STANCE / 'results.json').read_text())
    counts = json.loads((STANCE / 'counts.json').read_text())
    primary = results['primary']
    by_label = {r['label']: r for r in results['sensitivity'] + results['secondary']}
    total, wins = primary['n'], primary['successes']
    squared, half, back = (percent(int(wins[k]), total[k]) for k in ('squared_up', 'half_turned', 'back_turned'))
    low, high = primary[INTERVAL]
    first, second = primary['by_match'].values()
    return f'''<h2>相手守備者に正対していた保持と、半身だった保持で、最後のプレーが成功した割合に差は見られなかった</h2>
<p>ここまでは、相手ゴールを基準にして身体の向きを測った。
次に、相手守備者を基準にした身体の向きを調べた。
指導の現場では、ボールを持つ選手が相手守備者に身体の正面を向ける「正対」をすると、左右どちらへも行けるので有利だと言われる。</p>
<p>単位は、選手個人のボール保持1回である。
保持が終わる0.6秒前から0.3秒前までの0.3秒間に、ボールを持つ選手の身体の正面が、相手守備者のいる方向から何度ずれていたかを測った。
30°未満を正対、30°以上90°未満を半身、90°以上を相手守備者に背を向けた保持とした。
相手守備者は、ボールを持つ選手より相手ゴール側にいる、6 m以内で最も近い相手のフィールドプレーヤーである。</p>
<p>2試合の保持{counts['steps']['all_possessions']:,}件のうち、この条件に当たる保持は{sum(total.values())}件だった。</p>
{stance_image('stance-success-ja.png')}
<p>最後のプレーが成功した保持の割合は、正対で{squared}、半身で{half}、相手守備者に背を向けた保持で{back}だった。
成功は、ボールを持つ選手がパスを成功させた、シュートを打った、ファウルを受けた、のいずれかで保持が終わった場合である。
パスが失敗した保持と、ボールを失った保持を不成功とした。</p>
<p>正対と半身の保持を、状況をそろえて比べた。
そろえたのは、相手守備者との距離と相手守備者が近づく速さ、ボールを持つ選手の速さ、周りの相手と味方の人数、ピッチ上の位置、保持が始まってからの時間、局面である。
成功した割合について、正対から半身を引いた差は{points(primary[ADJUSTED])}ポイントで、95%区間は{points(low)}ポイントから{points(high)}ポイントだった。
試合ごとの差は{points(first)}ポイントと{points(second)}ポイントである。</p>
<p>結果を見る前に、差が正であること、95%区間が0を含まないこと、2試合とも差が正であることの3つを、基準として決めていた。
満たしたのは1つめだけである。
今回の2試合では、正対していた保持のほうが、最後のプレーが成功する割合が高いとは確かめられなかった。</p>
{stance_image('stance-difference-ja.png')}
<p>条件を変えた9つの結果でも、95%区間は0を含んだ。
相手守備者との距離の上限を4 mにすると、差は{points(by_label['reach_4m'][ADJUSTED])}ポイントで、正対のほうが低い値だった。
前方へのパスの成功で終わった保持の割合で比べても、差は{points(by_label['forward_pass_completed'][ADJUSTED])}ポイントだった。</p>
<p>相手守備者の決め方は、一度変えている。
最初の案では、相手ゴール側に限らず、4 m以内で最も近い相手のフィールドプレーヤーを相手守備者としていた。
この定義では正対の保持が{counts['byBand']['squared_up']}件で、比較に必要と決めていた100件に届かなかった。
区分ごとの件数だけを見て、いまの定義に変えた。
区分ごとの成功の割合は、定義を固定するまで見ていない。</p>
<p>この比較から「正対しても意味がない」とは言えない。
95%区間の幅は前後8ポイントほどあり、それより小さい差は確かめられない。
成功の大部分はパスの成功で、ボールを持つ選手が相手守備者をかわせたかどうかは測っていない。
時間とスペースに余裕のある選手ほど正対しやすいという偏りも、状況をそろえた比較で取り除けたとは限らない。</p>
'''


def main():
    results = json.loads((HERE / 'results.json').read_text())
    audit = json.loads((HERE / 'audit.json').read_text())
    groups = json.loads((HERE / 'groups.json').read_text())
    primary = results['primary']
    bands = results['description']['unadjustedForwardByFacing']
    toward, side, away = (bands[k] for k in ('toward_goal_under_60', 'sideways_60_120', 'toward_own_goal_over_120'))
    items = groups['groups']
    by_group = {g[GROUP]: g for g in items}
    name = JA.group_names
    low, high = primary[INTERVAL]
    exclusion_rows = '\n'.join(f"<tr><td>{label}</td><td class=n>{audit['exclusions'][key]}件</td></tr>"
                               for key, label in EXCLUSIONS)
    group_rows = '\n'.join(
        f"<tr><td>{name[g[GROUP]]}(G{g[GROUP]})</td><td class=n>{g['n']}件</td>"
        f"<td class=n>{median(g):.0f}°</td>"
        f"<td class=n>{g['opponent_distance_median']:.1f} m</td>"
        f"<td class=n>{percent(g['one_touch'], g['n'])}</td><td class=n>{share(g)}</td></tr>"
        for g in items)
    g3, g5, g6, g2 = (by_group[i] for i in (3, 5, 6, 2))
    html = f'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>パスを受ける前の身体の向きと、次のパス</title><style>{CSS}</style></head><body><main>
<h1>パスを受ける前の身体の向きは、次のパスの方向と関係するが、その大部分は位置と移動で説明できる</h1>
<p class="meta">SkillCorner Open Data、Aリーグ2024/25の2試合(Brisbane Roar対Perth Glory、Sydney FC対Adelaide United)。姿勢データとDynamic Eventsを使用。</p>

<p class="lede">相手ゴール側を向いてパスを受けた選手は、その保持の{share(toward)}を前方へのパスで終えた。
自陣ゴール側を向いてパスを受けた選手では{share(away)}だった。</p>
<p>この差は大きい。
ただし、選手がどこで、どちらへ動きながらパスを受けたかを先に予測に使うと、身体の向きを加えても、前方へパスを出すかどうかの予測はほとんど変わらなかった。
結果を見る前に決めた3つの基準のうち、満たしたのは1つだった。</p>
<p>身体の向きだけでは見えないものもあった。
ボールに触る前後3秒間の動きで分けた7つのグループごとに見ると、同じように自陣ゴール側を向いてパスを受けた選手でも、その後に向きを変える動きによって、前方へのパスで終えた割合が分かれた。</p>
<p>相手守備者を基準にした身体の向きも調べた。
ボールを持つ選手が相手守備者に正対していた保持と、半身だった保持で、最後のプレーが成功した割合に差は見られなかった。</p>

<h2>ボールに触る前の0.3秒間の、相手ゴールに対する身体の角度を測った</h2>
<p>分析の単位は、選手がパスを受けて始まる個人のボール保持1回である。
提供元のDynamic Eventsが記録した保持の開始を、ボールに触る時点として扱う。</p>
<p>身体の向きは、左右の肩を結ぶ線に垂直な水平方向とした。
選手の位置から相手ゴールの中央へ向かう方向を0°とする。
0°は相手ゴールを向いた状態、180°は自陣ゴールを向いた状態である。
ボールに触る前の0.3秒間の角度の中央値を、その保持の身体の向きとした。</p>
<p>下の6場面は、結果を見る前に決めた規則で選んだ。
身体の向きの3区分ごとに、位置と移動だけのモデルが予測した確率が全体の中央値に最も近い保持を、前方へパスを出した場面と出さなかった場面から1つずつ取っている。
青い矢印が、肩から求めた身体の正面である。</p>
{image('examples-ja.png')}
<p>この角度は肩の位置から推定した向きである。
視線、腰の向き、選手の意図は表さない。</p>

<h2>2試合の1,470件のうち、{primary['n']:,}件を対象にした</h2>
<p>2試合で、選手がパスを受けて始まった保持は{audit['receptions']:,}件あった。
次の条件に当たる{audit['receptions'] - audit['eligible']}件を外した。</p>
<table><tr><th>外した理由</th><th class=n>件数</th></tr>
{exclusion_rows}</table>
<p>対象の{primary['n']:,}件は60人の選手の保持で、{audit['eligibleEndType']['pass']:,}件がパスで、{audit['eligibleEndType']['possession_loss']}件がボールを失って終わった。
前方へのパスで終わった保持は{primary[FORWARD]}件である。
前方へのパスは、出し手の位置から狙った味方の位置への方向が、攻撃方向に対して45°以内のパスとした。
失敗したパスも含めている。</p>

<h2>相手ゴール側を向いてパスを受けた選手ほど、前方へのパスで保持を終えた</h2>
{image('forward-by-facing-ja.png')}
<p>前方へのパスで終えた割合は、相手ゴール側を向いてパスを受けた選手で{share(toward)}、横向きで受けた選手で{share(side)}、自陣ゴール側を向いて受けた選手で{share(away)}だった。
小さい丸は試合ごとの値で、2試合とも同じ順に並んだ。</p>
<p>この集計は、パスを受けた位置や相手守備者との距離をそろえていない。
自陣の低い位置で相手守備者から離れてパスを受ける選手は、相手ゴール側を向きやすく、前方にパスを出せる味方も多い。
身体の向きそのものの関係を知るには、こうした状況の違いを先に取り除く必要がある。</p>

<h2>選手の位置と移動を先に予測に使うと、身体の向きを加えても、予測の改善は不確かさの範囲に収まった</h2>
<p>比べたのは2つのモデルである。
基準のモデルは、パスを受けた選手の位置、移動の速さと方向、受けたパスの距離と角度、最も近い相手守備者との距離と方向、前方にいる味方の人数、攻撃側の局面を使う。
もう一方は、これに身体の向きを加える。
どちらも、評価に使う区間を学習から外して予測した。</p>
{image('log-loss-difference-ja.png')}
<p>対数損失は予測の外れ方を表す値で、小さいほどよい。
基準のモデルは{primary['log_loss_base']:.4f}、身体の向きを加えたモデルは{primary['log_loss_pose']:.4f}だった。
差は{signed(primary['difference'])}で、95%区間は{signed(low)}から{signed(high)}である。
区間は0を含む。</p>
<p>結果を見る前に、次の3つをすべて満たした場合に「身体の向きは、位置と移動だけでは分からない情報を持つ」と報告すると決めていた。</p>
<ul>
<li>2試合の前後半4区間を合わせた対数損失が、身体の向きを加えたモデルのほうで小さく、差の95%区間が0を含まない。結果は、区間が0を含んだ。</li>
<li>4区間のうち3区間以上で小さい。結果は{primary['halves_improved']}区間だった。</li>
<li>一方の試合で学習してもう一方の試合で評価した2通りの、どちらでも小さい。結果は{primary['matches_improved']}通りとも小さかった。</li>
</ul>
<p>満たしたのは3つめだけである。
今回の2試合では、身体の向きが、位置と移動だけでは分からない情報を持つとは確かめられなかった。</p>
<p>条件を変えた結果も、事前に決めた範囲ですべて示す。</p>
<div class="wide"><table><tr><th>変えた条件</th><th class=n>対象</th><th class=n>対数損失の差</th><th class=n>95%区間</th><th class=n>4区間</th><th class=n>2通り</th><th>3つの基準</th></tr>
{condition_rows(results['sensitivity'] + results['secondaryTurn'])}</table></div>
<p>前方へのパスと数える角度を60°以内に広げた場合だけ、3つの基準を満たした。
ボールに触る0.6秒前から0.3秒前の向きを使うと、予測は悪くなった。
身体の向きに予測に使える情報があるとすれば、それはボールに触る直前の向きにある。
1つの条件だけを取り上げて、主な結論を置き換えることはしない。</p>

<h2>自陣ゴール側を向いてパスを受けても、「大きく続けて向きを変える」グループでは前方へのパスが多かった</h2>
<p>身体の向きは、ボールに触る前の一時点の角度である。
選手がその後どう動いたかは含まない。
そこで、同じ保持が、9月に作った7つの動作グループのどれに入るかを調べた。
このグループは、ボールに触る1秒前から2秒後までの全身の姿勢と頭の動きを、選手の位置やパスの結果を使わずに分けたものである。</p>
<p>今回の対象のうち、頭の位置データの品質条件も満たし、グループが決まっている保持は{groups['joined']}件だった。</p>
{image('movement-groups-ja.png')}
<p>各行の4つの姿勢は、そのグループを代表する1場面の、1秒前、触る時、1秒後、2秒後である。
中央の点は1件ごとの身体の向きで、黒い線が中央値を示す。</p>
<div class="wide"><table><tr><th>グループ</th><th class=n>件数</th><th class=n>身体の向きの中央値</th><th class=n>最も近い相手守備者との距離の中央値</th><th class=n>ワンタッチのパス</th><th class=n>前方へのパスで終えた保持</th></tr>
{group_rows}</table></div>
<p>選手が自陣ゴール側を向いてパスを受けた保持が多いグループは2つある。
「{name[6]}」(中央値{median(g6):.0f}°)と「{name[3]}」(中央値{median(g3):.0f}°)である。
前方へのパスで終えた割合は、「{name[6]}」が{share(g6)}、「{name[3]}」が{share(g3)}だった。
「{name[6]}」の割合は、相手ゴール側を向いてパスを受けることが多い「{name[2]}」の{share(g2)}に近い。</p>
<p>最も低かったのは「{name[5]}」の{share(g5)}である。
このグループは身体の向きが0°近くから180°近くまで広がっていて、ワンタッチのパスが{percent(g5['one_touch'], g5['n'])}を占めた。</p>
<p>この比較には注意点が3つある。
グループはボールに触った後の2秒間も使って分けているので、向きを変えて前方へパスを出す動きそのものがグループに入っている。
グループから次のパスを予測したことにはならない。
また、この集計は定義を固定した後に行った探索で、「{name[6]}」は{g6['n']}件しかない。
前の節のモデルの比較には、グループを使っていない。</p>

<h2>相手守備者が近いほど、パスを受ける選手は自陣ゴール側を向いていた</h2>
<p>最も近い相手守備者が、パスを受ける選手から見て相手ゴール側にいる保持を取り出し、その距離と身体の向きを1件ずつ点で示す。</p>
{image('nearest-opponent-ja.png')}
<p>相手守備者との距離が2 m未満の保持では、身体の向きの中央値は141°だった。
2 mから5 mでは90°、5 mより遠い保持では35°である。</p>
<p>この図は観測した値をそのまま並べたもので、ピッチ上の位置や局面をそろえていない。
相手守備者が近づいたから選手が自陣ゴール側を向いた、とは言えない。
相手ゴールに近い場所ほど相手守備者が密集し、後ろ向きでパスを受ける場面も増えるためである。</p>

{squaring_section()}
<h2>結論の範囲</h2>
<ul>
<li>姿勢データがあるのは2試合で、独立した検証用の試合はない。この2試合は、定義を固定する前にも別の分析で見ている。</li>
<li>身体の向きは両肩の位置から推定した。視線や腰の向きは測っていない。</li>
<li>ボールに触る時点には、提供元が記録した保持の開始を使った。以前の分析で選手の動きから求めた候補との差は、中央値で0秒、ばらつきは約0.2秒だった。</li>
<li>前方へのパスと数える角度を60°以内に広げた場合だけ、基準を満たした。45°という角度の決め方に結果が左右される。</li>
<li>グループの比較は、定義を固定した後の探索である。件数の少ないグループがあり、グループは触った後の動きを含む。</li>
<li>正対の比較は、相手守備者の決め方を件数を見てから変えている。成功の決め方はパスの成功が中心で、相手守備者をかわせたかどうかは測っていない。</li>
</ul>
<p>定義は <code>PROTOCOL.md</code>、固定した時点のハッシュは <code>LOCK.json</code>、数値は <code>results.json</code>、<code>audit.json</code>、<code>groups.json</code> にある。
正対の分析の定義と数値は、<code>analysis/squaring-up/</code> の同じ名前のファイルにある。</p>
</main></body></html>
'''
    html = html.replace('。\n', '。')  # one sentence per source line, no gap between sentences when rendered
    (HERE / 'report-ja.html').write_text(html)
    print('report written', len(html) // 1024, 'KB')


if __name__ == '__main__':
    main()
