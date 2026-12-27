# 雪の森

リポジトリ直下から実行する。標準のカメラ、森林、風のシードを固定して比較できる。

```sh
python labs/weather3d/capture_mesh_scene.py labs/weather3d/empty-scene.json preview/snow.mp4 --mode snow --background misty_pines --sound --seconds 8 --fps 30 --setback 1.55 --aim-y .8 --fov 48 --wind-mode neural --style natural
node tools/check_snow3d.cjs
python labs/weather3d/check_snow_view.py
```

## 運動と収支

[輸送モデル](../../src/snow/transport.js) は地形配列、格子寸法、幹などの衝突判定、位置から風速を返す関数を受け取る。森では 32×16×32 の MAC 格子を 30 Hz で更新し、速度成分ごとの格子位置で三線形補間する。雨の粒子や水たまりは雪の描画ループでは進めない。雪が風を押し返す効果は含まない。

雪片の向きと投影面積は [flight.js](../../src/snow/flight.js) で更新する。[Heymsfield と Westbrook の落下速度の研究](https://doi.org/10.1175/2010JAS3379.1) にある投影面積への依存性を参考にした簡略モデルで、論文の抵抗係数を再現したものではない。森林の地面は 16×12 m、格子間隔 0.125 m。面積と仮定した密度 115 kg/m³ から雪の質量を深さに換算する。

[吹雪の輸送に関する研究](https://tc.copernicus.org/articles/20/3217/2026/) を参考に摩擦速度のしきい値を用いる。地表から 0.5 m で水平風速 U を取り、粗度長 0.002 m として u* ≈ 0.4 U / ln(0.5 / 0.002) と近似する。森林内部では対数風速分布は保証されない。削剥量は u*² としきい値の二乗の正の差に比例させ、確率的に代表粒子へ換算する。雪質や気温による固着、昇華、圧密、斜面の崩落、枝の積雪質量は未対応。枝の白さは法線による外観表現。

| URL 設定 | 既定値 | 用途 |
| --- | ---: | --- |
| snowDepth | 0.085 | 開始時の積雪深 m |
| snowCount | 17000 | 降雪の代表粒子数 |
| snowThreshold | 0.23 | 飛散開始の摩擦速度 m/s |
| snowErosion | 0.22 | 削剥係数。0 で再飛散を停止 |

代表粒子は降雪 0.16 g、再飛散 1.6 g。降雪粒子の退出・着地時に新たに上流や上端から補充し、外部流入に含める。観測降雪量への校正はしていない。初期の 2 秒間は風と雪を同時に助走する。snowBudget() の residualKg は初期質量 + 流入 − 流出 − 空中 − 地表。lift と returned は内部移動の累積で、複数回飛んだ雪を含む。空中の雪煙は粒子を光学用の 3D 格子に投影し、表示だけ領域端で弱める。別の質量には数えない。音は風速変化と揺れる枝、浮遊中の再飛散粒子数で制御する。

## 描画

[独立した描画パス](../../src/npr/style.js) は合成後の色と深度だけを読む。style=natural が標準。style=anime は寒色系の段階的な陰影と奥行き境界の輪郭、style=illustration は暖色のグラデーションと紙目を使う。画面空間の処理で、背景写真の中の木には個別の深度がない。check_snow_view.py は切替前後と巻き戻し後の色サンプル、質量収支、WebGL エラーを検査する。
