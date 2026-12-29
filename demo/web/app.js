(() => {
  'use strict';

  const byId = (id) => document.getElementById(id);
  const data = JSON.parse(byId('demo-data').textContent);
  const evidence = byId('evidence');
  const caseSelect = byId('case-select');
  const budgetInput = byId('budget');
  const batchRows = byId('batch-rows');
  const tourPanel = byId('tour');
  const tourToggle = byId('tour-toggle');
  const tourPointer = byId('tour-pointer');
  const clickHalo = byId('click-halo');
  const mouseAvailable = matchMedia('(hover: hover) and (pointer: fine)');
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const counts = new Intl.NumberFormat('zh-CN');
  const scores = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 2 });
  const languages = new Intl.DisplayNames('zh-CN', { type: 'language' });
  const tabs = { case: byId('tab-case'), batch: byId('tab-batch') };
  const modes = {
    original: byId('mode-original'),
    selected: byId('mode-selected'),
    full: byId('mode-full'),
  };

  const tourLength = 52;
  const tourSteps = [
    {
      start: 0, mode: 'original', refs: ['p00.3'],
      control: '#mode-original',
      caption: '原文回答「从2015年以来」，引用说的是主场使用时间。',
    },
    {
      start: 7, mode: 'selected', refs: ['p00.1'],
      control: '#mode-selected',
      caption: '选译一段，花 141 个源词元，找到了俱乐部成立日期。',
    },
    {
      start: 16, mode: 'selected', refs: ['p07.0', 'p00.0'], showGold: true,
      control: '#gold-toggle',
      caption: '日期答对了，标准证据仍漏引两句，其中一句说明租借关系。',
    },
    {
      start: 25, mode: 'full', refs: ['p00.3'],
      control: '#mode-full',
      caption: '全译花 719 个源词元，模型又引用了主场使用时间。',
    },
    {
      start: 32, budget: 100,
      control: '#tab-batch',
      caption: '题均预算 100，短段优先覆盖 612 题，答案 F1 在三种策略中最高。',
    },
    {
      start: 42, budget: 150,
      control: '[data-budget="150"]',
      caption: '题均预算 150，文字失配优先以 19.0119 的答案 F1 领先。',
    },
  ];

  let caseId = data.case_order[0];
  let mode = 'original';
  let showGold = false;
  let tour = null;
  let frameId = 0;

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function selectView(view) {
    for (const [name, tab] of Object.entries(tabs)) {
      const active = name === view;
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
      byId(`view-${name}`).hidden = !active;
    }
  }

  function scrollBehavior() {
    return reducedMotion.matches ? 'instant' : 'smooth';
  }

  function revealInPage(targets) {
    const padding = 12;
    const visibleTop = (tourPanel.hidden ? 0 : tourPanel.offsetHeight) + padding;
    const visibleBottom = window.innerHeight - padding;
    const places = targets.map((target) => target.getBoundingClientRect());
    const first = Math.min(...places.map((place) => place.top));
    const last = Math.max(...places.map((place) => place.bottom));
    const showAll = last - first <= visibleBottom - visibleTop;
    const top = showAll ? first : places[0].top;
    const bottom = showAll ? last : places[0].bottom;
    const offset = Math.min(0, top - visibleTop) || Math.max(0, bottom - visibleBottom);
    if (offset) window.scrollBy({ top: offset, behavior: scrollBehavior() });
  }

  function spotlightSentences(refs, focusTarget = false, scroll = true) {
    for (const marked of evidence.querySelectorAll('.is-spotlit')) {
      marked.classList.remove('is-spotlit');
    }

    const sentences = refs.map((ref) => byId(`sentence-${ref}`)).filter(Boolean);
    if (!sentences.length) return;
    for (const sentence of sentences) {
      sentence.closest('.paragraph').open = true;
      sentence.classList.add('is-spotlit');
    }
    if (!scroll) return;

    const primary = sentences[0];
    if (focusTarget) primary.focus({ preventScroll: true });
    const behavior = scrollBehavior();
    if (['auto', 'scroll'].includes(getComputedStyle(evidence).overflowY)) {
      const bounds = evidence.getBoundingClientRect();
      const places = sentences.map((sentence) => sentence.getBoundingClientRect());
      const first = Math.min(...places.map((place) => place.top));
      const last = Math.max(...places.map((place) => place.bottom));
      const center = last - first <= evidence.clientHeight - 24
        ? (first + last) / 2
        : (places[0].top + places[0].bottom) / 2;
      evidence.scrollTo({ top: evidence.scrollTop + center - bounds.top - evidence.clientHeight / 2, behavior });
    } else {
      const context = tour && !showGold ? [byId('case-answer')] : [];
      revealInPage([...sentences, ...context]);
    }
  }

  function sentenceText(text, language, ref) {
    const line = element('p', 'sentence-text');
    line.dir = 'auto';
    line.lang = language;
    let term;

    if (caseId === 822 && ref === 'p00.1') {
      term = text.match(/1945年6月28日|28 جون 1945|1945/)?.[0];
    } else if (caseId === 822 && ref === 'p00.3') {
      term = text.match(/2015年|2015/)?.[0];
    } else if (caseId === 822 && ref === 'p00.0') {
      term = text.match(/蒙特利德足球俱乐部|کلب ڈی فٹ بال مونٹیری/)?.[0];
    } else if (caseId === 822 && ref === 'p07.0') {
      term = text.match(/με δανεισμό από την Μοντερέι|借钱/)?.[0];
    } else if (caseId === 245 && ref === 'p01.0' && language === 'zh') {
      term = '量子力学';
    }

    const start = term ? text.indexOf(term) : -1;
    if (start < 0) {
      line.textContent = text;
    } else {
      line.append(text.slice(0, start), element('strong', 'key-text', term), text.slice(start + term.length));
    }
    return line;
  }

  function renderSentence(sentence, language, translated, isCited, isGold) {
    const row = element('div', 'sentence');
    row.id = `sentence-${sentence.id}`;
    row.dataset.sentence = sentence.id;
    row.tabIndex = -1;
    if (isCited) row.dataset.cited = '';
    if (isGold) row.dataset.gold = isCited ? 'cited' : 'missing';

    const translation = translated ? sentence.translation : null;
    const content = element('div', 'sentence-content');
    content.append(sentenceText(translation ?? sentence.text, translation === null ? language : 'zh', sentence.id));

    if (isCited) content.append(element('span', 'sentence-tag model-tag', '模型引用'));
    if (isGold) {
      content.append(element('span', 'sentence-tag reference-tag', isCited ? '标准证据' : '漏引的标准证据'));
    }
    if (translation !== null) {
      const original = element('details', 'source-version');
      original.append(element('summary', '', '对照原文'), sentenceText(sentence.text, language, sentence.id));
      content.append(original);
    }

    row.append(element('span', 'sentence-id', sentence.id), content);
    return row;
  }

  function renderEvidence(record, result, refs) {
    const cited = new Set(result.citations);
    const gold = new Set(showGold ? record.reference_support : []);
    const translated = new Set(result.translated_paragraphs);
    const relevant = [...(refs ?? []), ...cited, ...gold].map((ref) => ref.split('.')[0]);
    const byParagraph = new Map(record.paragraphs.map((paragraph) => [paragraph.id, paragraph]));

    // Preserve the source IDs while bringing referenced paragraphs into view.
    const order = new Set([...relevant, ...byParagraph.keys()]);
    const paragraphs = [];

    for (const id of order) {
      const paragraph = byParagraph.get(id);
      if (!paragraph) continue;
      const isTranslated = translated.has(id);
      const group = element('details', 'paragraph');
      group.open = relevant.includes(id) || (!relevant.length && id === record.paragraphs[0].id);
      group.dataset.paragraph = id;
      const summary = element('summary');
      const heading = isTranslated ? paragraph.translated_title : null;
      const title = element('bdi', 'paragraph-title', heading ?? paragraph.title);
      title.lang = heading === null ? paragraph.language : 'zh';
      const language = languages.of(paragraph.language);
      const status = isTranslated ? `${language} → 中文` : `${language}原文`;
      summary.append(element('span', 'paragraph-id', id), title, element('span', 'translation-state', status));
      const body = element('div', 'paragraph-body');
      for (const sentence of paragraph.sentences) {
        body.append(renderSentence(sentence, paragraph.language, isTranslated, cited.has(sentence.id), gold.has(sentence.id)));
      }
      group.append(summary, body);
      paragraphs.push(group);
    }

    evidence.replaceChildren(...paragraphs);
    evidence.scrollTop = 0;
  }

  function citation(ref, reference, alreadyCited) {
    const button = element('button', reference ? 'citation reference' : 'citation', ref);
    button.type = 'button';
    button.dataset.sentenceTarget = ref;
    if (reference) {
      const label = alreadyCited ? '已引用' : '漏引';
      button.dataset.cited = String(alreadyCited);
      button.append(element('span', 'citation-status', label));
      button.setAttribute('aria-label', `标准证据 ${ref}，${label}`);
    } else {
      button.setAttribute('aria-label', `查看模型引用 ${ref}`);
    }
    button.addEventListener('click', () => {
      closeTour();
      spotlightSentences([ref], true);
    });
    return button;
  }

  function renderCase(refs) {
    const record = data.cases[caseId];
    const result = record.modes[mode];
    const answer = byId('case-answer');
    caseSelect.value = String(caseId);
    byId('view-case').dataset.case = String(caseId);
    byId('view-case').dataset.mode = mode;
    byId('case-question').textContent = record.question;
    answer.textContent = result.answer;
    answer.classList.remove('is-spotlit');
    answer.dataset.result = result.answer_f1 === 100 ? 'match' : result.answer_f1 > 0 ? 'partial' : 'miss';
    byId('case-cost').textContent = counts.format(result.source_tokens);
    byId('answer-f1').textContent = scores.format(result.answer_f1);
    byId('support-f1').textContent = scores.format(result.support_f1);

    for (const [name, button] of Object.entries(modes)) {
      button.setAttribute('aria-pressed', String(mode === name));
      button.querySelector('[data-mode-cost]').textContent = counts.format(record.modes[name].source_tokens);
    }
    byId('citations').replaceChildren(...result.citations.map((ref) => citation(ref, false, false)));

    const goldToggle = byId('gold-toggle');
    goldToggle.setAttribute('aria-expanded', String(showGold));
    goldToggle.lastElementChild.textContent = showGold ? '收起标准证据' : '查看标准证据';
    byId('gold-panel').hidden = !showGold;
    byId('reference-answer').textContent = showGold ? record.reference_answer : '';
    byId('gold-refs').replaceChildren(...(showGold
      ? record.reference_support.map((ref) => citation(ref, true, result.citations.includes(ref)))
      : []));

    renderEvidence(record, result, refs);
    spotlightSentences(refs ?? result.citations, false, refs !== undefined);
  }

  function renderBudget(budget, spotlight = false) {
    const batch = data.batch;
    budgetInput.value = String(budget);
    budgetInput.setAttribute('aria-valuetext', `每题 ${budget} 个源词元`);
    byId('budget-value').textContent = counts.format(budget);
    byId('budget-total').textContent = counts.format(budget * batch.size);
    byId('batch-size').textContent = counts.format(batch.size);
    const baseline = byId('batch-baseline');
    if (baseline) baseline.textContent = batch.budgets[0][0].answer_f1.toFixed(4);

    for (const button of byId('budget-shortcuts').querySelectorAll('[data-budget]')) {
      button.setAttribute('aria-pressed', String(Number(button.dataset.budget) === budget));
    }

    const results = batch.budgets[budget];
    const bestScore = Math.max(...results.map((result) => result.answer_f1));
    const leaders = batch.strategies.filter((_, index) => results[index].answer_f1 === bestScore);
    const rows = batch.strategies.map((strategy, index) => {
      const result = results[index];
      const row = element('tr');
      row.dataset.strategy = strategy.id;
      if (leaders.length === 1 && leaders[0] === strategy) {
        row.classList.add('is-leader');
        if (spotlight) row.classList.add('is-spotlit');
      }

      const label = element('th', 'strategy-label', strategy.label);
      label.scope = 'row';
      const score = element('td', 'score-cell');
      const track = element('span', 'score-track');
      const fill = element('span', 'score-fill');
      fill.style.width = `${result.answer_f1}%`;
      track.setAttribute('aria-hidden', 'true');
      track.append(fill);
      score.append(element('span', 'score-number', result.answer_f1.toFixed(4)), track);

      row.append(label, element('td', 'covered', counts.format(result.covered)), element('td', 'budget-used', counts.format(result.used)), score);
      return row;
    });
    batchRows.replaceChildren(...rows);

    let verdict = '三种策略的答案 F1 相同。';
    if (leaders.length === 1) {
      verdict = `${leaders[0].label}的答案 F1 最高。`;
    } else if (leaders.length !== batch.strategies.length) {
      verdict = `${leaders.map((strategy) => strategy.label).join('、')}的答案 F1 并列最高。`;
    }
    byId('batch-verdict').textContent = verdict;

    const highlighted = batchRows.querySelector('.is-spotlit');
    if (highlighted && matchMedia('(max-width: 720px)').matches) {
      revealInPage([highlighted, budgetInput]);
    }
  }

  function displayTourStep(index) {
    const step = tourSteps[index];
    tour.index = index;
    byId('tour-count').textContent = `${index + 1} / ${tourSteps.length}`;
    byId('tour-caption').textContent = step.caption;
    const previous = byId('tour-prev');
    const next = byId('tour-next');
    const focused = document.activeElement;
    previous.disabled = index === 0;
    next.disabled = index === tourSteps.length - 1;
    if ((focused === previous && previous.disabled) || (focused === next && next.disabled)) {
      tourToggle.focus({ preventScroll: true });
    }

    if (step.budget === undefined) {
      caseId = 822;
      mode = step.mode;
      showGold = Boolean(step.showGold);
      selectView('case');
      renderCase(step.refs);
      byId('case-answer').classList.toggle('is-spotlit', index === 1);
    } else {
      selectView('batch');
      renderBudget(step.budget, true);
    }
  }

  function showTourPlayback() {
    tourToggle.textContent = tour.started !== null ? '暂停' : tour.elapsed >= tourLength * 1000 ? '重播' : '继续';
  }

  function showClick(x, y) {
    if (reducedMotion.matches) return;
    clickHalo.style.translate = `${x - 17}px ${y - 17}px`;
    for (const animation of clickHalo.getAnimations()) animation.cancel();
    clickHalo.animate([
      { opacity: .85, transform: 'scale(.32)' },
      { opacity: .72, offset: .32 },
      { opacity: 0, transform: 'scale(1.16)' },
    ], { duration: 620, easing: 'ease-out' });
  }

  function positionTourPointer(target, reading = false, press = false) {
    const bounds = target.getBoundingClientRect();
    const x = reading ? bounds.right + 6 : bounds.left + bounds.width * .77;
    const y = bounds.top + bounds.height * .66;
    tourPointer.hidden = bounds.width === 0 || x > window.innerWidth - 20 || y < 0 || y > window.innerHeight - 28;
    if (tourPointer.hidden) return;
    tourPointer.style.translate = `${x}px ${y}px`;
    if (press) showClick(x, y);
  }

  function updateTourPointer(elapsed) {
    if (!mouseAvailable.matches || reducedMotion.matches) {
      tourPointer.hidden = true;
      return;
    }
    const step = tourSteps[tour.index];
    const next = tourSteps[tour.index + 1];
    const offset = elapsed - step.start;
    let phase;
    if (next && elapsed >= next.start - .75) phase = 'next';
    else if (offset >= 3) phase = 'reading';
    else if (offset >= 2) phase = 'cite-press';
    else if (offset >= 1.37) phase = 'cite';
    else if (offset >= .26) phase = 'press';
    else phase = 'control';

    if (phase === tour.pointerPhase) return;
    tour.pointerPhase = phase;
    const citation = step.showGold ? '#gold-refs .citation:last-child' : '#citations .citation';
    const shortcut = `[data-budget="${step.budget}"]`;
    const reading = step.budget === undefined
      ? `[data-sentence="${step.refs[0]}"] .key-text`
      : '.comparison .is-leader .score-number';
    const cues = {
      next: next?.control,
      reading,
      cite: step.budget === undefined ? citation : shortcut,
      'cite-press': step.budget === undefined ? citation : shortcut,
      press: step.control,
      control: step.control,
    };
    const target = document.querySelector(cues[phase]);
    if (target) positionTourPointer(target, phase === 'reading', phase.endsWith('press'));
  }

  function playFrame(now) {
    if (tour === null || tour.started === null) return;
    const elapsed = Math.min(tourLength, (tour.elapsed + now - tour.started) / 1000);
    const index = tourSteps.findIndex((_, i) => i === tourSteps.length - 1 || elapsed < tourSteps[i + 1].start);
    byId('tour-progress').value = elapsed;
    if (index !== tour.index) displayTourStep(index);
    updateTourPointer(elapsed);

    if (elapsed < tourLength) {
      frameId = requestAnimationFrame(playFrame);
    } else {
      tour.elapsed = tourLength * 1000;
      tour.started = null;
      tourPointer.hidden = true;
      showTourPlayback();
    }
  }

  function seekTour(index, playing) {
    cancelAnimationFrame(frameId);
    const offset = tourSteps[index].start;
    tour.elapsed = offset * 1000;
    tour.started = playing ? performance.now() : null;
    tour.pointerPhase = null;
    if (!playing) tourPointer.hidden = true;
    byId('tour-progress').value = offset;
    displayTourStep(index);
    showTourPlayback();
    if (playing) frameId = requestAnimationFrame(playFrame);
  }

  function startTour() {
    tour = { index: 0, elapsed: 0, started: null };
    tourPanel.hidden = false;
    byId('tour-start').setAttribute('aria-expanded', 'true');
    if (mouseAvailable.matches && !reducedMotion.matches) positionTourPointer(byId('tour-start'));
    seekTour(0, true);
    tourToggle.focus({ preventScroll: true });
  }

  function closeTour(restoreFocus = false) {
    if (tour === null) return;
    cancelAnimationFrame(frameId);
    tour = null;
    tourPanel.hidden = true;
    tourPointer.hidden = true;
    byId('tour-start').setAttribute('aria-expanded', 'false');
    byId('case-answer').classList.remove('is-spotlit');
    batchRows.querySelector('.is-spotlit')?.classList.remove('is-spotlit');
    if (restoreFocus) byId('tour-start').focus();
  }

  function toggleTour() {
    if (tour.started !== null) {
      cancelAnimationFrame(frameId);
      tour.elapsed += performance.now() - tour.started;
      tour.started = null;
      tourPointer.hidden = true;
    } else if (tour.elapsed >= tourLength * 1000) {
      seekTour(0, true);
      return;
    } else {
      tour.started = performance.now();
      tour.pointerPhase = null;
      frameId = requestAnimationFrame(playFrame);
    }
    showTourPlayback();
  }

  for (const [view, tab] of Object.entries(tabs)) {
    tab.addEventListener('click', () => {
      closeTour();
      selectView(view);
    });
    tab.addEventListener('keydown', (event) => {
      const keys = { ArrowLeft: view === 'case' ? 'batch' : 'case', ArrowRight: view === 'case' ? 'batch' : 'case', Home: 'case', End: 'batch' };
      const next = keys[event.key];
      if (next === undefined) return;
      event.preventDefault();
      closeTour();
      selectView(next);
      tabs[next].focus();
    });
  }

  caseSelect.addEventListener('change', () => {
    closeTour();
    caseId = Number(caseSelect.value);
    mode = 'original';
    showGold = false;
    renderCase();
  });
  for (const [name, button] of Object.entries(modes)) {
    button.addEventListener('click', () => {
      closeTour();
      mode = name;
      renderCase();
    });
  }
  byId('gold-toggle').addEventListener('click', () => {
    closeTour();
    showGold = !showGold;
    const record = data.cases[caseId];
    const missed = record.reference_support.filter((ref) => !record.modes[mode].citations.includes(ref)).reverse();
    renderCase(showGold && missed.length ? missed : undefined);
  });

  budgetInput.max = String(data.batch.max_budget);
  budgetInput.addEventListener('input', () => {
    closeTour();
    renderBudget(budgetInput.valueAsNumber);
  });
  for (const button of byId('budget-shortcuts').querySelectorAll('[data-budget]')) {
    button.addEventListener('click', () => {
      closeTour();
      renderBudget(Number(button.dataset.budget));
    });
  }

  byId('tour-start').addEventListener('click', startTour);
  byId('tour-prev').addEventListener('click', () => seekTour(tour.index - 1, tour.started !== null));
  tourToggle.addEventListener('click', toggleTour);
  byId('tour-next').addEventListener('click', () => seekTour(tour.index + 1, tour.started !== null));
  byId('tour-exit').addEventListener('click', () => closeTour(true));
  document.addEventListener('pointerdown', (event) => {
    if (event.isPrimary && event.button === 0 && event.target.closest('button:not(:disabled), summary, select, #budget')) {
      showClick(event.clientX, event.clientY);
    }
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && tour !== null) closeTour(true);
  });

  selectView('case');
  renderCase();
  renderBudget(100);
})();
