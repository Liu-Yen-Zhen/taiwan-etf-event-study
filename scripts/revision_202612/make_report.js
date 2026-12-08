const fs = require('fs');
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell,
  WidthType, ShadingType, AlignmentType, LevelFormat, PageBreak, BorderStyle,
  Footer, PageNumber, LineRuleType, ImageRun, VerticalAlign,
} = require('docx');

const OUT = process.argv[2];
const IMG = process.argv[3];
const FONT = { ascii: 'Arial', hAnsi: 'Arial', cs: 'Arial', eastAsia: 'Heiti TC' };
const CONTENT_W = 9638; // A4 11906 - 2 x 1134
const M = '−'; // minus sign

const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const runs = (parts) => parts.map((p) => (typeof p === 'string' ? new TextRun(p) : new TextRun(p)));
const body = (...parts) => new Paragraph({ style: 'Body', children: runs(parts) });
const note = (t) => new Paragraph({ style: 'Note', children: [new TextRun(t)] });
const caption = (t) => new Paragraph({ style: 'Caption', children: [new TextRun(t)] });
const bullet = (...parts) => new Paragraph({ style: 'Body', numbering: { reference: 'bullets', level: 0 }, children: runs(parts) });
let listId = 0;
const numbered = (items) => {
  const ref = `num${listId++}`;
  numberingConfigs.push({ reference: ref, levels: [
    { level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 480, hanging: 360 } } } },
  ] });
  return items.map((it) => new Paragraph({ style: 'Body', numbering: { reference: ref, level: 0 },
    children: runs(Array.isArray(it) ? it : [it]) }));
};
const b = (text) => ({ text, bold: true });

const border = { style: BorderStyle.SINGLE, size: 4, color: 'BFBFBF' };
const noBorder = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
const borders = { top: border, bottom: border, left: border, right: border };

// align: array of 'L' | 'C' | 'R' per column; boldRows: set of row indexes
const table = (widths, rows, opts = {}) => {
  const align = opts.align || widths.map((_, j) => (j === 0 ? 'L' : 'C'));
  const boldRows = new Set(opts.boldRows || []);
  const shadeRows = new Set(opts.shadeRows || []);
  const fix = (t, i, j) => (opts.asciiParens && i > 0 && j > 0 ? t.replace(/（/g, ' (').replace(/）/g, ')') : t);
  const A = { L: AlignmentType.LEFT, C: AlignmentType.CENTER, R: AlignmentType.RIGHT };
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: widths,
    rows: rows.map((r, i) => new TableRow({
      tableHeader: i === 0,
      cantSplit: true,
      children: r.map((t, j) => new TableCell({
        width: { size: widths[j], type: WidthType.DXA },
        borders,
        verticalAlign: VerticalAlign.CENTER,
        shading: i === 0 ? { type: ShadingType.CLEAR, color: 'auto', fill: 'E9EEF4' }
          : (shadeRows.has(i) ? { type: ShadingType.CLEAR, color: 'auto', fill: 'F6F8FA' } : undefined),
        margins: { top: 70, bottom: 70, left: 100, right: 100 },
        children: [new Paragraph({
          style: 'Cell',
          keepNext: i < rows.length - 1,
          alignment: i === 0 ? (j === 0 ? AlignmentType.LEFT : AlignmentType.CENTER) : A[align[j]],
          children: fix(t, i, j).split('\n').map((s, k) => new TextRun({ text: s, bold: i === 0 || boldRows.has(i), break: k > 0 ? 1 : 0 })),
        })],
      })),
    })),
  });
};
const spacer = () => new Paragraph({ style: 'Body', spacing: { after: 0 }, children: [] });

// key-number tiles
const tile = (big, small, w) => new TableCell({
  width: { size: w, type: WidthType.DXA },
  borders: { top: noBorder, bottom: noBorder, left: { style: BorderStyle.SINGLE, size: 18, color: '257DE0' }, right: noBorder },
  shading: { type: ShadingType.CLEAR, color: 'auto', fill: 'F3F6FA' },
  margins: { top: 140, bottom: 140, left: 200, right: 160 },
  children: [
    new Paragraph({ style: 'TileBig', children: [new TextRun(big)] }),
    new Paragraph({ style: 'TileSmall', children: [new TextRun(small)] }),
  ],
});
const gap = (w) => new TableCell({ width: { size: w, type: WidthType.DXA },
  borders: { top: noBorder, bottom: noBorder, left: noBorder, right: noBorder }, children: [new Paragraph('')] });
const tiles = (items) => {
  const g = 160; const w = Math.floor((CONTENT_W - g * 2) / 3); const last = CONTENT_W - g * 2 - w * 2;
  const widths = [w, g, w, g, last];
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: widths,
    rows: [new TableRow({ children: [
      tile(items[0][0], items[0][1], w), gap(g), tile(items[1][0], items[1][1], w), gap(g), tile(items[2][0], items[2][1], last),
    ] })],
  });
};

const callout = (...parts) => new Paragraph({
  style: 'Callout',
  shading: { type: ShadingType.CLEAR, color: 'auto', fill: 'F3F6FA' },
  border: { left: { style: BorderStyle.SINGLE, size: 24, color: '191919', space: 8 } },
  children: runs(parts),
});

const numberingConfigs = [
  { reference: 'bullets', levels: [
    { level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 480, hanging: 280 } } } },
  ] },
];

const img = fs.readFileSync(IMG);

const children = [
  // ───────── 標題與摘要 ─────────
  new Paragraph({ style: 'Title', children: [new TextRun('台灣高息 ETF 指數調整的反向效應')] }),
  new Paragraph({ style: 'Subtitle', children: [new TextRun('新成分股在公告與生效前後的價格變化、可預測性與交易可行性')] }),
  new Paragraph({ style: 'Meta', children: [new TextRun('研究對象：0056、00713、00919｜38 次成分股調整（2017–2025 年）')] }),
  new Paragraph({ style: 'Meta', spacing: { after: 280 }, children: [new TextRun('劉晏禎｜2026 年 5 月完成初版，2026 年 12 月修訂')] }),

  callout(b('結論：'), `高息 ETF 新納入的股票，在名單生效後的 20 個交易日內，平均落後大盤 3.7%；還原股利、扣除個股 β 之後仍然顯著。但如果想在公告前預測名單、提前買進，樣本外 3 次調整扣除交易成本後是虧損的，這個做多策略不可行。`),
  spacer(),
  tiles([
    ['36 次', '有價格資料的成分股調整，共 303 筆新納入個股'],
    [`${M}3.7%`, `生效後 20 個交易日的平均超額報酬（t = ${M}4.19，36 次中 29 次為負）`],
    [`${M}0.27%`, '提前買進策略扣除手續費與證交稅後的每次平均報酬（樣本外 3 次）'],
  ]),

  h2('重點摘要'),
  ...numbered([
    [b('生效後的反向效應最穩健。'), `以生效日為基準，新成分股在生效後 20 個交易日平均落後加權報酬指數 3.68%，30 日落後 4.23%；扣除個股 β 後仍有 ${M}2.99%（t = ${M}3.40）。`],
    [b('公告前確實有漲幅，但主要來自 00919。'), '00919 新成分股公告前 30 日平均跑贏大盤 5.10%，6 次調整全部為正；但三檔合計在 2024–2025 年，公告前 5 日只剩 +0.28%，已不顯著。'],
    [b('0056 的時間差解釋了前一版的矛盾。'), '0056 的生效日在公告後約 11 個交易日，前一版看到的「公告後上漲」其實是生效前的漲幅；改用生效日對齊後，三檔 ETF 都是「生效前漲、生效後跌」。'],
    [b('誰會被納入，可以部分預測。'), '用殖利率、成交金額等 7 個特徵，樣本外 Top-10 命中率 22.0%，約為隨機選股（6.09%）的 3.6 倍。'],
    [b('但提前買進的策略不賺錢。'), `00919 樣本外 3 次調整，扣除成本後平均 ${M}0.27%；即使完美預測名單，持有期間也只有 +0.15%（未扣成本），因為近期公告前的漲幅已經消失。`],
  ]),

  new Paragraph({ children: [new PageBreak()] }),

  // ───────── 1 ─────────
  h1('1　研究問題'),
  body('高息 ETF 依照指數規則定期調整成分股。指數公司公布新名單後，ETF 必須在生效日前後買進新成分股、賣出被剔除的股票。這些買賣是因為「規則」而發生，和公司本身的基本面無關，因此很適合用來觀察一件事：大量、而且可以事先預期的買盤，會不會暫時把股價推高？推高之後，會不會再跌回來？'),
  body('本研究以 0056、00713、00919 三檔高息 ETF 為對象，回答三個問題：'),
  ...numbered([
    '新成分股在「公告日」與「生效日」前後，相對大盤的表現如何？',
    '能不能在公告前，預測哪些股票會被納入？',
    '如果能預測，提前買進在扣除交易成本後能不能賺錢？',
  ]),

  // ───────── 2 ─────────
  h1('2　資料與方法'),
  h2('2.1　事件樣本'),
  body('事件為三檔 ETF 的成分股調整，公告日與生效日取自指數編製機構的調整公告。共 38 次調整、435 筆新納入紀錄；其中 36 次調整、303 筆紀錄有完整的價格資料，進入統計檢定。'),
  caption('表 1　事件樣本'),
  table([1500, 1300, 2000, 1900, 1338, 1600], [
    ['ETF', '調整次數', '公告日期間', '公告到生效', '新納入紀錄', '進入檢定'],
    ['0056', '15', '2017/06–2025/12', '約 11 個交易日', '94', '13 次／61 筆'],
    ['00713', '17', '2017/12–2025/12', '1 個交易日', '278', '17 次／179 筆'],
    ['00919', '6', '2023/05–2025/12', '1 個交易日', '63', '6 次／63 筆'],
    ['合計', '38', '', '', '435', '36 次／303 筆'],
  ], { boldRows: [4], shadeRows: [4] }),
  note('註：部分股票的價格資料從 2022 年 9 月才開始，2017 年至 2022 年上半年共有 132 筆新納入紀錄沒有價格資料，未進入檢定；其中 0056 在 2020 年 12 月與 2022 年 6 月兩次調整整次缺資料。'),

  h2('2.2　價格與股利還原'),
  body('個股日收盤價來自 FinMind（2016–2026 年，234 檔）。高息股多在 6 至 9 月除息，如果直接用未還原的收盤價，除息當天的跳空會被誤算成「下跌」。本研究中約四分之一的紀錄（435 筆中有 101 筆）在生效後 20 個交易日內遇到除權息，平均除權息幅度約 5.7%，影響不能忽略。因此本文的報酬一律還原股利：'),
  bullet(b('上市股票：'), '用證交所除權息計算結果表的「除權息前收盤價」與「除權息參考價」計算還原因子。'),
  bullet(b('上櫃股票（8 檔）：'), '用 FinMind 的除權息結果表。'),
  bullet(b('大盤基準：'), '發行量加權股價報酬指數（含股利），讓個股與大盤都以含息報酬比較。'),
  note('前一版報告使用未還原股價與加權指數；兩種做法的差異列在第 7 節。'),

  h2('2.3　名詞與檢定方式'),
  table([2300, 7338], [
    ['名詞', '意思'],
    ['超額報酬', '個股當天報酬減去加權報酬指數當天報酬；正值代表當天跑贏大盤。'],
    ['累積超額報酬（CAR）', `把一段期間每天的超額報酬加總。例如 T[${M}5, 0] 代表公告前 5 個交易日到公告當天。`],
    ['公告日 T、生效日 E', 'T 是指數公司公布新名單的日子；E 是新名單開始生效的日子，ETF 在 E 前後換股。00713 與 00919 的 E 是 T 的下一個交易日；0056 的 E 約在 T 之後 11 個交易日。'],
    ['事件層級平均', '先把同一次調整的所有新成分股平均成一個數字，再對各次調整取平均。本文的主要數字都是這種平均。'],
    ['t 值', '平均值除以標準誤。絕對值大於 2，大致代表在 5% 水準下顯著不為 0。'],
  ], { align: ['L', 'L'] }),
  spacer(),
  body(b('為什麼用事件層級檢定：'), '同一次調整的股票在同一段時間被買進，也受到同樣的市場波動影響，報酬彼此高度相關，不能當成互相獨立的樣本。如果直接拿 303 筆個股做 t 檢定，標準誤會被低估、顯著性會被高估。因此本文以 36 次調整為樣本做 t 檢定，個股層級的結果只列為參考。'),

  // ───────── 3 ─────────
  h1('3　發現一：生效後一個月，新成分股平均落後大盤 3–4%'),
  new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 60, after: 60 },
    children: [new ImageRun({ type: 'png', data: img, transformation: { width: 640, height: 342 },
      altText: { title: '圖 1', description: '以生效日對齊的累積超額報酬', name: 'fig1' } })] }),
  caption(`圖 1　以生效日對齊的累積超額報酬（還原股利，相對加權報酬指數）`),
  note(`每次調整先平均，再對各次調整平均；只納入前後 30 個交易日資料都完整的 35 次調整。每條線在生效日歸零，左側數值代表「從那天到生效日累積跑贏大盤多少」，例如 0056 在第 ${M}30 日為 ${M}7.3%，代表生效前 30 個交易日內，新成分股累積跑贏大盤約 7.3%。`),
  caption('表 2　以生效日為基準的累積超額報酬（事件層級平均，括號內為 t 值）'),
  table([1600, 900, 1900, 1900, 1900, 1438], [
    ['範圍', '樣本', `生效前 10 日\nE[${M}10, 0]`, '生效後 20 日\nE[+1, +20]', '生效後 30 日\nE[+1, +30]', '生效後 20 日\n為負的次數'],
    ['三檔合計', '36 次', '+2.02%（2.46）', `${M}3.68%（${M}4.19）`, `${M}4.23%（${M}3.69）`, '29／36'],
    ['0056', '13 次', '+4.13%（2.32）', `${M}5.44%（${M}2.73）`, `${M}5.66%（${M}2.24）`, '10／13'],
    ['00713', '17 次', '+1.26%（1.48）', `${M}2.91%（${M}3.24）`, `${M}3.32%（${M}2.51）`, '15／17'],
    ['00919', '6 次', `${M}0.38%（${M}0.27）`, `${M}2.04%（${M}1.38）`, `${M}3.74%（${M}1.67）`, '4／6'],
    ['個股層級', '303 筆', '+0.67%（1.94）', `${M}2.95%（${M}6.73）`, `${M}3.73%（${M}7.29）`, '—'],
  ], { boldRows: [1], shadeRows: [1], asciiParens: true }),
  note('註：「個股層級」一列把 303 筆個股直接平均，t 值會高估，只供參考。0056 在 2025 年 12 月那次調整的價格資料只到生效後第 27 個交易日。圖 1 只納入前後資料完整的樣本，所以數字和表 2 略有差異。'),
  bullet(b('整體：'), `新成分股在生效後 20 個交易日平均落後大盤 3.68%（t = ${M}4.19，p < 0.001），36 次調整中有 29 次為負；拉長到 30 日，落後 4.23%。`),
  bullet(b('0056 的形態最完整：'), '生效前 10 日跑贏大盤 4.13%，生效後 20 日落後 5.44%，漲上去的幅度在一個月內大致吐回。'),
  bullet(b('00713 最穩定：'), '17 次調整中有 15 次在生效後 20 日為負。'),
  bullet(b('00919 生效後的跌幅不顯著，原因有二：'), '一是只有 6 次調整；二是它的生效日只比公告日晚一天，下跌在公告後就開始了（見發現二）。'),
  body(b('可能的解釋：'), 'ETF 和提前卡位的資金在生效日前集中買進，把價格暫時推高；生效後買盤消失，價格逐漸回落，也就是所謂的「暫時性價格壓力」。不過本研究沒有 ETF 實際的成交明細，只能說資料「符合」這個解釋，不能直接證明。'),

  // ───────── 4 ─────────
  h1('4　發現二：公告前有漲幅，但集中在 00919，且近兩年轉弱'),
  caption('表 3　以公告日為基準的累積超額報酬（事件層級平均，括號內為 t 值）'),
  table([1560, 900, 1794, 1794, 1794, 1796], [
    ['範圍', '樣本', `公告前 30 日\nT[${M}30, 0]`, `公告前 5 日\nT[${M}5, 0]`, '公告後 5 日\nT[0, +5]', '公告後 30 日\nT[+1, +31]'],
    ['三檔合計', '36 次', '+2.17%（2.32）', '+1.00%（2.38）', '+0.56%（1.08）', `${M}2.62%（${M}2.51）`],
    ['0056', '13 次', '+1.33%（0.71）', '+0.25%（0.31）', '+1.48%（1.83）', `${M}1.16%（${M}0.56）`],
    ['00713', '17 次', '+1.77%（1.43）', '+1.24%（2.08）', '+0.87%（1.54）', `${M}2.90%（${M}2.20）`],
    ['00919', '6 次', '+5.10%（3.43）', '+1.96%（3.17）', `${M}2.33%（${M}1.39）`, `${M}4.99%（${M}2.12）`],
    ['2017–2021 年', '18 次', '+1.16%（0.86）', '+0.96%（1.58）', '+1.39%（2.31）', `${M}1.99%（${M}1.21）`],
    ['2022–2023 年', '8 次', '+3.89%（2.64）', '+2.00%（1.98）', '+1.07%（0.97）', `${M}1.00%（${M}0.76）`],
    ['2024–2025 年', '10 次', '+2.59%（1.27）', '+0.28%（0.42）', `${M}1.33%（${M}1.21）`, `${M}5.04%（${M}2.51）`],
  ], { boldRows: [1], shadeRows: [1], asciiParens: true }),
  spacer(),
  bullet(b('00919 的公告前漲幅最明顯：'), '公告前 30 日平均跑贏大盤 5.10%、公告前 5 日跑贏 1.96%，6 次調整全部為正；公告後立刻轉弱，公告後 30 日落後 4.99%。00919 規模大、市場關注度高，資金在公告前就先卡位，符合這個形態。'),
  bullet(b('其他兩檔較弱：'), '00713 公告前 5 日 +1.24%，接近顯著（p ≈ 0.054）；0056 公告前幾乎沒有漲幅。'),
  bullet(b('近兩年轉弱：'), '公告前 5 日的漲幅在 2022–2023 年最高（+2.00%），到 2024–2025 年只剩 +0.28%（t = 0.42）。「公告前提前買進」的空間在近期明顯縮小，這也是發現四中策略失敗的直接原因。'),
  h2('0056 為什麼看起來不一樣'),
  body('前一版報告看到 0056 公告後 11 日上漲 4.53%（t = 2.56），當時解讀為「0056 選股規則透明，市場在公告後才反應」。但 0056 的生效日約在公告後 11 個交易日，這段上漲正好落在「公告後、生效前」，其實就是生效前的買盤。改用生效日對齊後（表 2），0056 和其他兩檔的形態一致：生效前漲、生效後跌。'),

  // ───────── 5 ─────────
  h1('5　發現三：誰會被納入，可以部分預測'),
  body(b('方法：'), `在公告前第 14 個交易日（T${M}14），對每檔候選股計算 7 個公開資訊特徵：殖利率、殖利率在候選池中的排名、60 日平均成交金額、60 日波動度、60 日 β、動能（T${M}104 至 T${M}44 的累積報酬），以及是否曾經是該 ETF 的成分股，用來預測它會不會被納入。以 2023 年（含）以前的 28 次調整訓練模型，2024 年以後的 10 次調整（0056 兩次、00713 四次、00919 四次）作為樣本外測試。`),
  caption('表 4　樣本外 Top-10 命中率（邏輯斯迴歸）'),
  table([2600, 2600, 2400, 2038], [
    ['範圍', '模型 Top-10 命中率', '隨機基準', '倍數'],
    ['三檔合計', '22.0%', '6.09%', '3.6 倍'],
    ['00713', '37.5%', '9.11%', '4.1 倍'],
    ['00919', '15.0%', '5.37%', '2.8 倍'],
    ['0056', '5.0%', '3.23%', '1.5 倍'],
  ], { boldRows: [1], shadeRows: [1] }),
  note('Top-10 命中率：每次調整中，模型機率最高的 10 檔有幾成真的被納入。隨機基準為候選池中實際被納入的比例。'),
  bullet(b('最重要的特徵是殖利率：'), '隨機森林的特徵重要性中，殖利率（26.3%）與殖利率排名（23.0%）合計約一半，其次是成交金額（14.5%），和高息指數「依殖利率選股、並要求流動性」的規則一致。'),
  bullet(b('三檔差異大：'), '00713 最容易預測；0056 的命中率接近隨機。'),
  bullet(b('00919 單獨模型：'), '只用 00919 資料訓練的 XGBoost，樣本外 Top-10 命中率 50%（基準 9.53%），但只有 3 次測試調整，不足以下結論。'),
  bullet(b('限制：'), '候選池由 0050、0056、00713、00919 歷史上出現過的成分股組成，等於事先排除了從來沒被選過的股票，可能高估預測能力。'),

  // ───────── 6 ─────────
  h1('6　發現四：提前買進的做多策略，扣除成本後不可行'),
  body(b('策略設計（00919）：'), `在 T${M}14 收盤，等權買進模型機率最高的 K 檔股票，持有到公告後第一個交易日收盤賣出。樣本外為 2024 年 12 月、2025 年 6 月、2025 年 12 月三次調整。交易成本以手續費 0.1425%（買賣各一次）加證交稅 0.3% 計算，來回合計 0.585%。`),
  caption('表 5　策略的平均每次報酬（樣本外 3 次調整）'),
  table([4838, 2400, 2400], [
    ['情境', 'K = 10', 'K = 5'],
    ['不計成本', '+0.32%', '+0.46%'],
    ['扣手續費與證交稅（來回 0.585%）', `${M}0.27%`, `${M}0.13%`],
    ['再加滑價（每邊 0.2%）', `${M}0.67%`, `${M}0.53%`],
  ]),
  spacer(),
  bullet(b('模型不如隨機：'), '隨機選 10 檔（模擬 1,000 次）的報酬中位數為 +0.74%，比模型的 +0.32% 還高。'),
  bullet(b('完美預測也沒用：'), `直接買進最後真的被納入的股票，持有期間平均只有 +0.15%（未扣成本）。改成 T${M}5 買進，完美預測的報酬變成 ${M}1.08%；改用 T${M}7 並扣除大盤，也是 ${M}1.48%。`),
  bullet(b('問題不在選股，而在漲幅消失：'), '樣本外三次調整的公告前漲幅沒有出現，和表 3 中 2024–2025 年公告前 5 日只剩 +0.28% 一致。K = 10 的損益兩平成本只有 0.32%，低於台股實際的最低成本 0.585%。'),
  bullet(b('股利檢查：'), '模型選出的股票與實際被納入的股票，在三次持有期間都沒有遇到除權息，未還原股價不影響這部分的數字。'),
  body(b('結論：'), '在目前的資料與模型下，這個做多策略不建議實作。'),

  // ───────── 7 ─────────
  h1('7　穩健性檢查'),
  body('主要結果「生效後 20 日落後大盤」在不同算法下的表現如下：'),
  caption('表 6　生效後 20 日累積超額報酬 E[+1, +20] 的穩健性（三檔合計）'),
  table([4638, 1700, 1500, 1800], [
    ['算法', '平均', 't 值', '為負的調整次數'],
    ['未還原股價、相對加權指數（前一版做法）', `${M}4.32%`, `${M}4.32`, '29／36'],
    ['還原股利、相對加權報酬指數（本文主結果）', `${M}3.68%`, `${M}4.19`, '29／36'],
    ['再扣除個股 β', `${M}2.99%`, `${M}3.40`, '26／36'],
    ['個股層級平均（不先按調整平均，303 筆）', `${M}2.95%`, `${M}6.73`, '—'],
    ['2017–2021 年（18 次）', `${M}4.94%`, `${M}3.32`, '15／18'],
    ['2022–2023 年（8 次）', `${M}1.07%`, `${M}1.28`, '6／8'],
    ['2024–2025 年（10 次）', `${M}3.49%`, `${M}2.54`, '8／10'],
  ], { boldRows: [2], shadeRows: [2] }),
  note('β 以生效日前第 260 到第 40 個交易日的日報酬估計（避開公告前後），有 272 筆紀錄有足夠資料。除「個股層級」一列外，皆為事件層級平均。'),
  bullet(b('股利：'), '還原股利後，跌幅從 4.32% 縮小到 3.68%，約 0.6 個百分點來自除息，但結果仍然顯著。'),
  bullet(b('β：'), '新成分股的 β 中位數約 0.64，屬於低 β 股票；生效後 20 日大盤（含息）平均上漲約 3.4%，低 β 股票在大盤上漲時本來就容易落後。扣除 β 後效果縮小到 −2.99%，但仍顯著（p ≈ 0.002）。'),
  bullet(b('期間：'), '三個期間方向一致；2022–2023 年較弱且不顯著。'),
  bullet(b('檢定方式：'), `個股層級的 t 值（${M}6.73）遠高於事件層級（${M}4.19），說明若把同一次調整的股票當成獨立樣本，會明顯高估顯著性。`),

  // ───────── 8 ─────────
  h1('8　研究限制'),
  bullet(b('樣本小：'), '36 次調整中，00919 只有 6 次；策略的樣本外只有 3 次。'),
  bullet(b('事件表不完整：'), '2026 年 10 月對照官方公告複查時發現，0056 在 2023、2024、2025 年 6 月的定期審核，以及只有刪除、沒有新增的季度調整，沒有收錄在事件表中；其餘事件的公告日與生效日都和官方公告一致。'),
  bullet(b('早期價格資料缺漏：'), '132 筆 2017 年至 2022 年上半年的紀錄沒有價格資料，早期樣本可能偏向特定股票。'),
  bullet(b('機制沒有直接驗證：'), '沒有 ETF 實際的成交明細，無法確認買盤來自 ETF 本身還是提前卡位的資金。'),
  bullet(b('成交假設偏樂觀：'), '策略以收盤價成交、沒有考慮市場衝擊；部分高息股成交量不大，實際成本可能更高。'),
  bullet(b('只檢驗了做多：'), '「生效後放空」還沒有回測。'),

  // ───────── 9 ─────────
  h1('9　結論與下一步'),
  body('這份研究最穩健的發現不是「公告前會漲」，而是「生效後會跌」。三檔高息 ETF 的新成分股，在生效後 20 至 30 個交易日平均落後大盤 3% 至 4%；還原股利、扣除 β、改用事件層級檢定之後仍然顯著。公告前的漲幅在 00919 最明顯，但近兩年已經轉弱，因此「預測名單、提前買進」的策略在樣本外扣除成本後虧損，不建議實作。'),
  h2('下一步'),
  ...numbered([
    [b('檢驗生效後放空或減碼：'), `表 2 的 ${M}3.7% 只是事件平均，還要納入借券費用、券源，以及股東會與除權息前的停券與強制回補（6 月的調整剛好落在這段期間）。做法是先寫好規則，再用樣本外資料驗證。`],
    [b('補齊事件與價格資料：'), '加入 0056 漏收的三次 6 月審核與只有刪除的調整，並補上 2022 年以前缺漏的個股價格，重跑全部檢定。'],
    [b('反方向已結案：'), `2026 年 10 月另外檢驗過「買進被剔除的股票、持有 20 個交易日」的策略，扣除成本後平均 +0.23%，但落後同期 0050 達 2.45%，未通過事先訂好的門檻，已結案。`],
  ]),

  // ───────── 附錄 ─────────
  h1('附錄 A　本次修訂內容（相對於 2026 年 5 月版）'),
  bullet(b('新增：'), '以生效日對齊的分析（發現一）、事件層級檢定、股利還原與含息大盤、β 調整與分期檢查。'),
  bullet(b('修正：'), '前一版把「公告後第 1 到第 31 個交易日」標示為「生效後 30 日」；0056 的生效日在公告後約 11 日，兩者並不相同。'),
  bullet(b('修正：'), '前一版寫三檔 ETF「方向完全一致」，但以公告日對齊時，0056 公告後 11 日其實是上漲；本版以生效日對齊說明原因。'),
  bullet(b('修正：'), '前一版強調的「預測命中率 50%」只來自 00919 的 3 次測試調整；本版改以三檔合計 10 次測試的 22.0% 為主要數字，00919 事件數統一為 6 次。'),

  h1('附錄 B　研究過程中的自我修正'),
  bullet(b('公告前 30 日 CAR 的橫斷面迴歸，R² 從 0.345 降到 0.072：'), '原本的動能特徵與 CAR 的計算期間重疊，等於用部分答案去預測答案；改成不重疊的期間後，解釋力大幅下降。'),
  bullet(b('公告後 30 日 CAR 的橫斷面迴歸，R² 從 0.214 升到 0.312：'), `資料來源在部分公司行動日把價格記成 0，產生 ${M}100% 的假報酬（例如 5347 世界先進，Cook's D = 0.445）；清理後結果反而更穩定。`),
  bullet(b('本次修訂：'), '發現原始股價沒有還原除權息，改用還原股價與含息大盤重算全部事件研究結果（第 7 節）。'),

  h1('附錄 C　資料來源與程式'),
  bullet(b('股價：'), 'FinMind 日收盤價（2016–2026 年）。'),
  bullet(b('除權息：'), '臺灣證券交易所除權息計算結果表（上市）、FinMind 除權息結果表（上櫃）。'),
  bullet(b('大盤：'), '臺灣證券交易所發行量加權股價報酬指數。'),
  bullet(b('事件：'), '指數編製機構的成分股調整公告。'),
  bullet(b('程式碼：'), 'github.com/Liu-Yen-Zhen/taiwan-etf-event-study'),
];

const doc = new Document({
  creator: '劉晏禎',
  lastModifiedBy: '劉晏禎',
  title: '台灣高息 ETF 指數調整的反向效應',
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: 'Title', name: 'Title', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 40, bold: true, color: '191919' },
        paragraph: { spacing: { before: 0, after: 120 }, keepNext: true } },
      { id: 'Subtitle', name: 'Subtitle', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 26, color: '333333' },
        paragraph: { spacing: { before: 0, after: 160 }, keepNext: true } },
      { id: 'Meta', name: 'Meta', basedOn: 'Normal', quickFormat: true,
        run: { font: FONT, size: 20, color: '555555' },
        paragraph: { spacing: { before: 0, after: 40 } } },
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 30, bold: true, color: '191919' },
        paragraph: { spacing: { before: 400, after: 160 }, keepNext: true, keepLines: true, outlineLevel: 0,
          border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: '8C8C8C', space: 4 } } } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 25, bold: true, color: '191919' },
        paragraph: { spacing: { before: 260, after: 100 }, keepNext: true, keepLines: true, outlineLevel: 1 } },
      { id: 'Body', name: 'Body', basedOn: 'Normal', quickFormat: true,
        run: { font: FONT, size: 22 },
        paragraph: { spacing: { before: 0, after: 100, line: 340, lineRule: LineRuleType.EXACT } } },
      { id: 'Callout', name: 'Callout', basedOn: 'Normal', quickFormat: true,
        run: { font: FONT, size: 23 },
        paragraph: { spacing: { before: 0, after: 120, line: 360, lineRule: LineRuleType.EXACT }, indent: { left: 160, right: 160 } } },
      { id: 'Note', name: 'Note', basedOn: 'Normal', quickFormat: true,
        run: { font: FONT, size: 19, color: '555555' },
        paragraph: { spacing: { before: 80, after: 160, line: 280, lineRule: LineRuleType.EXACT } } },
      { id: 'Caption', name: 'Caption', basedOn: 'Normal', quickFormat: true,
        run: { font: FONT, size: 21, bold: true, color: '191919' },
        paragraph: { spacing: { before: 200, after: 100 }, keepNext: true } },
      { id: 'Cell', name: 'Cell', basedOn: 'Normal', quickFormat: true,
        run: { font: FONT, size: 20 },
        paragraph: { spacing: { before: 0, after: 0, line: 280, lineRule: LineRuleType.EXACT } } },
      { id: 'TileBig', name: 'TileBig', basedOn: 'Normal', quickFormat: true,
        run: { font: FONT, size: 40, bold: true, color: '191919' },
        paragraph: { spacing: { before: 0, after: 60 } } },
      { id: 'TileSmall', name: 'TileSmall', basedOn: 'Normal', quickFormat: true,
        run: { font: FONT, size: 19, color: '444444' },
        paragraph: { spacing: { before: 0, after: 0, line: 270, lineRule: LineRuleType.EXACT } } },
    ],
  },
  numbering: { config: numberingConfigs },
  sections: [{
    properties: {
      page: { size: { width: 11906, height: 16838 },
        margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } },
    },
    footers: {
      default: new Footer({ children: [new Paragraph({
        alignment: AlignmentType.CENTER,
        children: [new TextRun({ text: '台灣高息 ETF 指數調整的反向效應｜劉晏禎　', size: 17, color: '888888' }),
          new TextRun({ children: [PageNumber.CURRENT], size: 17, color: '888888' })],
      })] }),
    },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log('wrote', OUT, buf.length, 'bytes');
});
