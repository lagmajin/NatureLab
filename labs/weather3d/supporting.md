# 雨の脇役粒子

既存の森や都市に追加するときは capture_mesh_scene.py に --supporting を渡す。単独のプリセットは --debris-preset supporting。種類を限定する --debris-kinds mud bubble fiber はプリセットより優先する。ブラウザでは supporting=1、debrisPreset=supporting、debrisKinds=mud,bubble,fiber に対応する。

- litter、grass、fluff は枯れ葉片、草、綿毛。回転、姿勢と揚力の変化、上昇流への追従を使う。
- paper、film、fiber は紙、薄膜、繊維。折れ曲がる帯の幅、透過、面密度を変える。
- shell、insect は暗い虫の破片と能動飛行。後者は風に自力の加速度を加える。
- sand は低い跳躍、mud は着地点からの射出、bubble は流れに乗る短寿命の輪。
- mist は既存の着水ミストを強める。aerosol は[多孔質表面への雨滴衝突の研究](https://www.nature.com/articles/ncomms7083)を参考に、浅い場所の衝突で地表の光学的な濁りを増やす。領域共通の減衰変数で、多孔性や気泡の破裂過程は解かない。

風と地形を渡して使う createFragmentDynamics の step(t,dt,hits) は任意の着地点列 {x,z,speed,id} を受け取る。雨側では先頭 1024 個以内の雨粒から風更新ごとに最大 8 点を抽出。GPU 読み戻しは着地由来の種類が有効な場合だけ。最大 96 個の表示用モデルで、発生数は物理個数ではなく、泥や泡は水量・土砂収支に加算しない。物性、飛行挙動、発生率は演出用の仮定。

--debris-kinds cone で松ぼっくりを選べる。風による加速、着地後の転がり抵抗、水深による減速を近似する。進んだ距離を半径で割り回転角に加える。鱗片形状による上下動は演出用で、個別の鱗片や地形の斜面との剛体接触までは解かない。rolledM は全個体の地上移動距離の累積。
