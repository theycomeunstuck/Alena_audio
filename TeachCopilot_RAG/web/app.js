(() => {
  'use strict';
  const API = '';
  const tokenKey = 'teachcopilot.session';
  const greeting = 'Привет! Расскажи, что разбираете, и я помогу найти следующий шаг.';
  const state = { token: sessionStorage.getItem(tokenKey), account: null, profile: {}, features: {}, learners: [], learnerId: null, dashboard: null, topics: [], task: null, proposal: null, revision: null, chatByLearner: new Map(), nextStepsByLearner: new Map(), learningSessionsByLearner: new Map(), pendingMessages: new Map(), chatTopicsByLearnerSubject: new Map(), memoryCorrectionJobs: new Map(), memoryChanges: null, memoryViewRevision: 0, viewRevision: 0 };
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const el = (tag, cls, value) => { const node = document.createElement(tag); if (cls) node.className = cls; if (value !== undefined) node.textContent = value; return node; };
  const cleanFictionalPrefix = text => String(text || '').trim().replace(/^(?:DEMO|Демо|вымышленный)(?:\s*[–\u2014-]\s*|\s+)/iu, '').trim();
  const initials = text => cleanFictionalPrefix(text).split(/[\s–\u2014-]+/).filter(Boolean).slice(0, 2).map(part => part[0] || '').join('').toLocaleUpperCase('ru') || '?';
  const languageLabel = value => ({ russian: 'Русский', ru: 'Русский', english: 'Английский', en: 'Английский', spanish: 'Испанский', es: 'Испанский' })[String(value || '').toLocaleLowerCase('ru')] || String(value || '');
  const displayName = account => account?.display_name || account?.email || 'Пользователь';
  const errorText = error => error?.message || 'Попробуйте ещё раз.';
  let toastTimer;
  let loginBusy = false;
  const guidedContexts = new Map();
  const autonomousContexts = new Map();
  const sessionRecovery = new Map();
  const sessionClosures = new Map();
  const conversationViews = new Map();
  const ownArchiveViews = new Map();
  const dailyCheckins = new Map();
  let checkinObserver = null;
  let learningArchive = null;
  let lessonProcessingRequest = null;
  let catalogRequest;
  let guidedViewRevision = 0;
  let chatReturnAttempt = null;
  const guidedTopic = 'math.g4.numbers.division_by_1_2_digit';
  const guidedTopicTitle = 'Деление на однозначное и двузначное число';
  const autonomousProtocol = 'autonomous-division-v1';

  async function request(path, { responseType, ...options } = {}) {
    const requestToken = state.token;
    const headers = new Headers(options.headers || {});
    if (requestToken) headers.set('Authorization', `Bearer ${requestToken}`);
    if (options.body !== undefined) headers.set('Content-Type', 'application/json');
    let response;
    try { response = await fetch(`${API}${path}`, { ...options, headers, body: options.body === undefined ? undefined : JSON.stringify(options.body) }); }
    catch { throw new Error('Нет связи с локальным сервером. Проверьте, что приложение запущено.'); }
    if (response.status === 401 && requestToken && requestToken === state.token) { signOutLocal(); showLogin('Сеанс завершён. Войдите снова.'); throw new Error('Сеанс завершён. Войдите снова.'); }
    if (response.ok && responseType === 'blob') return response.blob();
    let data = {};
    try { data = await response.json(); } catch { /* empty response */ }
    if (!response.ok) {
      const detail = typeof data.detail === 'string' ? data.detail : data.detail?.reason;
      const messages = { 403: 'У этой учётной записи нет доступа к этому действию.', 404: 'Запись не найдена. Обновите список и попробуйте снова.', 409: 'Данные изменились или запрос ещё обрабатывается. Обновите состояние и повторите действие.', 422: 'Проверьте заполненные поля и повторите запрос.', 429: 'Очередь заполнена. Повторите запрос позже.', 502: 'Локальная модель не смогла подготовить ответ. Попробуйте ещё раз.', 503: 'Учебный сервис сейчас недоступен. Проверьте запуск базы и локальной модели.' };
      const error = new Error(messages[response.status] || detail || `Ошибка сервера (${response.status}).`); error.status = response.status; error.detail = detail; throw error;
    }
    return data;
  }
  function showLogin(message = '') {
    $('#workspace').hidden = true; $('#login-view').hidden = false;
    $('#login-error').hidden = !message; $('#login-error').textContent = message;
    $('#demo-login').hidden = true;
    $('#login-intro').textContent = 'Используйте выданную учётную запись учителя или ученика.';
    request('/auth/demo').then(data => {
      const available = data.enabled === true && ['teacher', 'student'].every(role => data.roles?.includes(role));
      $('#demo-login').hidden = !available;
      $('#login-intro').textContent = available ? 'Выберите демонстрацию или войдите в свою учётную запись.' : 'Используйте выданную учётную запись учителя или ученика.';
    }).catch(() => { $('#demo-login').hidden = true; });
  }
  function signOutLocal() {
    guidedContexts.clear(); autonomousContexts.clear(); sessionRecovery.clear(); sessionClosures.clear(); guidedViewRevision++; chatReturnAttempt = null;
    resetLearningArchive();
    resetMemoryReview();
    conversationViews.clear(); ownArchiveViews.clear(); dailyCheckins.clear(); checkinObserver?.disconnect();
    $('#daily-checkin').hidden = true; $('#daily-checkin-answer').value = '';
    $('#conversation-memory-section').hidden = true; $('#conversation-memory-cards').replaceChildren();
    state.token = null; state.account = null; state.profile = {}; state.features = {}; state.learnerId = null; sessionStorage.removeItem(tokenKey);
    state.learners = []; state.dashboard = null; state.topics = []; state.task = null; state.proposal = null; state.revision = null; state.chatByLearner.clear(); state.nextStepsByLearner.clear(); state.learningSessionsByLearner.clear(); state.pendingMessages.clear(); state.chatTopicsByLearnerSubject.clear(); state.memoryCorrectionJobs.clear(); state.viewRevision++;
    $('#learner-list').replaceChildren(); $('#learner-count').textContent = '–'; $('#roster-empty').hidden = true; $('#profile-content').hidden = true; $('#loading-state').hidden = true; $('#error-state').hidden = true; $('#empty-profile').hidden = false;
    $('#account-name').textContent = ''; $('#role-label').textContent = ''; $('#learner-name').textContent = ''; $('#learner-avatar').textContent = ''; $('#profile-grade').textContent = ''; $('#profile-meta').textContent = ''; $('#current-goal').textContent = ''; $('#goal-subject').textContent = ''; $('#revision-label').textContent = ''; $('#zone-map').replaceChildren(); $('#history-list').replaceChildren(); $('#task-cards').replaceChildren(); $('#task-result').hidden = true; $('#proposal-result').replaceChildren(); $('#proposal-result').hidden = true;
    $('#topic-select').replaceChildren(new Option('Выберите тему', '')); $('#observation-topic').replaceChildren(new Option('Выберите тему', '')); $('#chat-subject').value = 'math'; $('#edit-goal').value = ''; $('#edit-interests').value = '';
    $('#chat-log').replaceChildren(el('div', 'chat-bubble assistant', greeting)); $('#chat-input').value = ''; $('#lesson-notes').value = ''; $('#observation-notes').value = ''; $('#observation-task').value = ''; $('#assessment-pair').value = ''; $('#observation-difficulty').value = 'medium';
    resetLearningAction();
    $('#email').value = ''; $('#password').value = '';
    $('#teacher-actions').hidden = true; $('#student-actions').hidden = true; $('#action-empty').hidden = false;
    $('#memory-section').hidden = true; $('#memory-history').replaceChildren(); $('#memory-status').textContent = ''; $('#next-step-result').replaceChildren(); $('#next-step-result').hidden = true; $('#next-step-status').textContent = ''; $('#memory-method').value = 'personal_memory'; $('#request-next-step').disabled = false; renderLearningSession();
    $('#memory-diagnostics-section').hidden = true; $('#memory-diagnostics-index').replaceChildren(); $('#memory-diagnostics-results').replaceChildren(); $('#memory-diagnostics-status').textContent = ''; $('#diagnostics-query').value = ''; $('#diagnostics-budget').value = ''; $('#diagnostics-mode').value = 'hybrid';
    $('#chat-memory-method').value = 'tail'; $('#memory-summaries').replaceChildren();
    if ($('#edit-dialog').open) $('#edit-dialog').close();
    $('#workspace').hidden = true; showLogin();
  }
  async function boot() {
    if (!state.token) return showLogin();
    try {
      const data = await request('/auth/me'); state.account = data.account; state.profile = data.profile || data.account?.profile || {}; state.features = data.features || {};
      renderTimezonePreference();
      const autonomousOption = $('#chat-mode option[value="autonomous_division"]');
      autonomousOption.hidden = !state.features.autonomous_division;
      autonomousOption.disabled = !state.features.autonomous_division;
      for (const selector of ['#memory-method', '#chat-memory-method']) {
        const picker = $(selector);
        const graphOption = $('option[value="personal_graph"]', picker);
        graphOption.hidden = !state.features.personal_graph;
        graphOption.disabled = !state.features.personal_graph;
        const personalOption = $('option[value="personal_memory"]', picker);
        personalOption.hidden = state.features.personal_memory === false;
        personalOption.disabled = state.features.personal_memory === false;
        picker.value = selector === '#chat-memory-method' || state.features.personal_memory === false ? 'tail' : 'personal_memory';
      }
      if (!state.account || !['teacher', 'student'].includes(state.account.role)) throw new Error('Для этой учётной записи рабочее место недоступно.');
      $('#login-view').hidden = true; $('#workspace').hidden = false;
      $('#account-name').textContent = displayName(state.account); $('#role-label').textContent = state.account.role === 'teacher' ? 'Учитель' : 'Ученик';
      $('#workspace-label').textContent = state.account.role === 'teacher' ? 'Рабочее место учителя' : 'Мой учебный профиль';
      $('#teacher-actions').hidden = state.account.role !== 'teacher'; $('#student-actions').hidden = state.account.role !== 'student';
      $('#memory-section').hidden = state.account.role !== 'teacher';
      $('#memory-diagnostics-section').hidden = state.account.role !== 'teacher';
      $('#action-empty').hidden = state.account.role === 'student';
      $('#roster-title').textContent = state.account.role === 'teacher' ? 'Ученики' : 'Мой профиль';
      $('#learner-filter').hidden = state.account.role === 'student';
      $('#edit-profile').hidden = state.account.role !== 'teacher';
      await loadLearners();
      catalogRequest = loadCatalog().catch(err => toast(errorText(err)));
    } catch (error) { showLogin(errorText(error)); }
  }
  async function loadLearners() {
    const list = $('#learner-list'); list.replaceChildren();
    list.append(el('div', 'state-message', 'Загружаем список…'));
    try {
      const data = await request('/learners');
      state.learners = Array.isArray(data.learners) ? data.learners : [];
      $('#learner-count').textContent = String(state.learners.length);
      renderRoster();
      if (!state.learners.length) { state.learnerId = null; showEmptyProfile(); return; }
      const desired = state.account.role === 'student' ? state.account.learner_id || state.learners[0].learner_id : state.learnerId;
      const first = state.learners.find(row => row.learner_id === desired) || state.learners[0];
      selectLearner(first.learner_id);
    } catch (error) { list.replaceChildren(); $('#roster-empty').hidden = false; $('#roster-empty').textContent = errorText(error); showError(error); }
  }
  function learnerRecord(row) { return row.profile || row; }
  function renderRoster() {
    const list = $('#learner-list'); list.replaceChildren(); $('#roster-empty').hidden = state.learners.length > 0;
    state.learners.forEach(row => {
      const card = learnerRecord(row), name = card.pseudonym || card.display_name || row.learner_id || 'Ученик';
      const button = el('button', `learner-item${row.learner_id === state.learnerId ? ' selected' : ''}`);
      button.type = 'button'; button.setAttribute('role', 'listitem'); button.dataset.id = row.learner_id;
      button.append(el('span', 'learner-avatar', initials(name)));
      const info = el('span'); info.append(el('strong', '', name), el('small', '', card.grade ? `${card.grade} класс` : 'Учебный профиль'));
      button.append(info); button.addEventListener('click', () => selectLearner(row.learner_id)); list.append(button);
    });
    filterRoster();
  }
  function filterRoster() {
    const query = ($('#learner-filter').value || '').trim().toLocaleLowerCase('ru'); let shown = 0;
    $$('.learner-item', $('#learner-list')).forEach(item => { const visible = item.textContent.toLocaleLowerCase('ru').includes(query); item.hidden = !visible; if (visible) shown++; });
    $('#roster-empty').hidden = !!query || state.learners.length > 0;
    if (query && !shown) { $('#roster-empty').hidden = false; $('#roster-empty').textContent = 'Совпадений нет. Попробуйте другое имя.'; }
    else if (!query && state.learners.length) $('#roster-empty').hidden = true;
  }
  function showEmptyProfile() { $('#profile-content').hidden = true; $('#loading-state').hidden = true; $('#error-state').hidden = true; $('#empty-profile').hidden = false; $('#action-empty').hidden = false; }
  function showError(error) { $('#profile-content').hidden = true; $('#loading-state').hidden = true; $('#empty-profile').hidden = true; $('#error-state').hidden = false; $('#error-text').textContent = errorText(error); }
  async function selectLearner(id) {
    const viewRevision = ++state.viewRevision;
    guidedViewRevision++; chatReturnAttempt = null;
    if (state.learnerId !== id) resetLearningAction();
    state.learnerId = id; state.dashboard = null; state.task = null; state.proposal = null; renderRoster();
    resetLearningArchive();
    resetMemoryReview();
    if (state.account?.role === 'student') { renderChatHistory(id); restoreLearningSession(); loadAssignments(); }
    renderNextStep(); $('#memory-history').replaceChildren(); $('#memory-summaries').replaceChildren(); $('#memory-status').textContent = '';
    $('#memory-diagnostics-section').hidden = true; $('#memory-diagnostics-index').replaceChildren(); $('#memory-diagnostics-results').replaceChildren(); $('#memory-diagnostics-status').textContent = '';
    $('#conversation-memory-section').hidden = true; $('#conversation-memory-cards').replaceChildren(); $('#daily-checkin').hidden = true;
    $('#own-conversation-history').open = false; $('#own-conversation-history-log').replaceChildren(); $('#own-conversation-history-status').textContent = '';
    checkinObserver?.disconnect();
    $('#profile-content').hidden = true; $('#error-state').hidden = true; $('#empty-profile').hidden = true; $('#loading-state').hidden = false; $('#action-empty').hidden = true;
    $('#task-result').hidden = true; $('#proposal-result').hidden = true;
    try {
      const data = await request(`/learners/${encodeURIComponent(id)}/dashboard`);
      if (viewRevision !== state.viewRevision) return;
      state.dashboard = data; state.revision = data.revision ?? data.profile?.revision ?? 1;
      renderDashboard(data); $('#loading-state').hidden = true; $('#profile-content').hidden = false;
      $('#action-empty').hidden = true;
      fillTopicOptions();
      if (state.account?.role === 'student') {
        renderLearningSession();
        if (state.features.conversation_memory) loadConversationMemory();
        if (state.features.daily_checkin) loadDailyCheckin();
        if ($('#chat-mode').value === 'autonomous_division') refreshAutonomous(); else refreshGuided();
      }
      renderNextStep();
      if (state.account?.role === 'teacher') { loadMemory(); loadMemoryDiagnostics(); const pending = state.nextStepsByLearner.get(id); if (pending?.job_id && !pending.result && !pending.finished) pollNextStep(id, pending.job_id, viewRevision); }
    } catch (error) { if (viewRevision !== state.viewRevision) return; showError(error); $('#action-empty').hidden = true; }
  }
  const subjectTitles = { math: 'Математика', python: 'Python', programming: 'Программирование', scratch: 'Scratch', general: 'Общее занятие' };
  const topicTitle = topic => topic?.topic_title || topic?.title || topic?.title_ru || topic?.name || topic?.topic || subjectTitles[topic?.topic_id || topic?.id] || topic?.topic_id || topic?.id || 'Тема не указана';
  function normalizeTopics(data) { return Array.isArray(data.topics) ? data.topics : Array.isArray(data) ? data : []; }
  function topicRows(dashboard) { return dashboard?.zpd?.topics || dashboard?.zone_report?.topics || dashboard?.profile?.zpd?.topics || []; }
  function renderDashboard(d) {
    const p = d.profile || {}, rag = p.rag_context || {}, goal = rag.current_goal || p.current_goal || {};
    const name = p.pseudonym || p.display_name || state.learners.find(x => x.learner_id === state.learnerId)?.profile?.pseudonym || 'Ученик';
    $('#learner-name').textContent = name; $('#learner-avatar').textContent = initials(name);
    $('#profile-grade').textContent = p.grade ? `Учебный профиль · ${p.grade} класс` : 'Учебный профиль';
    const meta = [p.language ? `Язык: ${languageLabel(p.language)}` : '', Array.isArray(p.interests) && p.interests.length ? `Интересы: ${p.interests.slice(0, 3).join(', ')}` : ''].filter(Boolean).join(' · ');
    $('#profile-meta').textContent = meta;
    $('#current-goal').textContent = p.goal?.text || goal.goal || goal.description || (state.account.role === 'student' ? 'Цель ещё не указана' : 'Добавьте цель в профиле или заметках к занятию');
    const goalTopic = goal.topic_id ? topicById(goal.topic_id) : null;
    $('#goal-subject').textContent = p.goal?.topic || (goalTopic ? topicTitle(goalTopic) : goal.topic_id ? topicTitle({ topic_id: goal.topic_id }) : '');
    $('#revision-label').textContent = state.account.role === 'teacher' && d.revision ? `Версия профиля ${d.revision}` : '';
    renderZones(topicRows(d)); renderHistory(d.history?.observations || d.observations || []);
    if (state.account.role === 'teacher') { $('#edit-goal').value = goal.goal || ''; $('#edit-interests').value = (p.interests || []).join(', '); }
  }
  function topicById(id) { return state.topics.find(t => (t.topic_id || t.id) === id); }
  function zoneInfo(row) {
    const evidence = row.evidence || {}, status = row.evidence_status || 'insufficient';
    const studentZone = state.account.role === 'student';
    const progress = String(row.progress || '');
    const established = studentZone
      ? !['Продолжаем наблюдать', 'Нужно проверить'].includes(progress)
      : status === 'confirmed' && evidence.sufficient === true;
    let zone = studentZone
      ? (progress === 'Получается самостоятельно' ? 'mastered' : progress === 'Учится с поддержкой' ? 'zpd' : progress === 'Нужна подготовительная опора' ? 'outside' : 'unknown')
      : established ? (row.confirmed_zone || 'unknown') : 'unknown';
    const mapping = {
      mastered: ['Самостоятельно', 'В сопоставимых заданиях справляется без подсказок', '#3e796b'],
      independent: ['Самостоятельно', 'В сопоставимых заданиях справляется без подсказок', '#3e796b'],
      zpd: ['С поддержкой', 'Получается с доступной опорой взрослого', '#cf7430'],
      assisted: ['С поддержкой', 'Получается с доступной опорой взрослого', '#cf7430'],
      outside: ['Пока не получилось с совместной помощью', 'В последних сопоставимых попытках не получилось самостоятельно и при совместном решении со взрослым. Это описывает только эти попытки.', '#986c64'],
      unknown: ['Нужно проверить', status === 'stale' ? 'Наблюдения устарели – их стоит повторить' : status === 'inconclusive' ? 'Результаты пока расходятся' : 'Пока недостаточно проверок', '#728d9a'],
      observe: ['Нужно проверить', 'Пока недостаточно проверок', '#728d9a'],
      not_started: ['Нужно проверить', 'Пока нет наблюдений по этой теме', '#728d9a'],
      not_yet: ['Нужно проверить', 'Пока нет наблюдений по этой теме', '#728d9a']
    };
    const selection = mapping[zone] || mapping.observe;
    const successful = Number(evidence.independent_successes || evidence.independent_success_count || 0) + Number(evidence.assisted_successes || evidence.assisted_success_count || 0);
    const attempts = Number(evidence.independent_attempts || evidence.independent_attempt_count || 0) + Number(evidence.assisted_attempts || evidence.assisted_attempt_count || 0);
    const note = row.confirmed_reason || (established ? `${successful} успешных попыток из ${attempts}` : selection[1]);
    return { ...selection, title: selection[0], note, count: attempts ? `${attempts} наблюд.` : 'нет данных', established, color: selection[2] };
  }
  function renderZones(rows) {
    const map = $('#zone-map'); map.replaceChildren();
    const buckets = [
      { key: 'independent', title: 'Самостоятельно', color: '#3e796b', tests: r => zoneInfo(r).title === 'Самостоятельно' },
      { key: 'support', title: 'С поддержкой', color: '#cf7430', tests: r => zoneInfo(r).title === 'С поддержкой' },
      { key: 'outside', title: 'Пока не получилось с совместной помощью', color: '#986c64', tests: r => zoneInfo(r).title === 'Пока не получилось с совместной помощью' },
      { key: 'unknown', title: 'Нужно проверить', color: '#728d9a', tests: r => zoneInfo(r).title === 'Нужно проверить' }
    ];
    for (const bucket of buckets) {
      const matched = rows.filter(bucket.tests), section = el('section', 'zone'); section.style.setProperty('--zone-color', bucket.color);
      const header = el('div', 'zone-head'); header.append(el('h3', '', bucket.title), el('span', 'zone-count', `${matched.length} тем`)); section.append(header);
      if (!matched.length) section.append(el('p', 'zone-empty', 'Тем пока нет'));
      const pills = el('div', 'topic-pills');
      matched.forEach(row => {
        const id = row.topic_id || row.id, t = topicById(id) || row, button = el('button', 'topic-pill', topicTitle(t)); button.type = 'button'; button.title = zoneInfo(row).note;
        if (state.account.role === 'teacher') button.addEventListener('click', () => { $('#topic-select').value = id || ''; $('#observation-topic').value = id || ''; loadMemory(); document.querySelector('[data-panel="action-panel"]').click(); });
        else { button.disabled = true; button.setAttribute('aria-label', `${topicTitle(t)}. ${zoneInfo(row).title}`); }
        pills.append(button);
      });
      section.append(pills);
      map.append(section);
    }
    if (!rows.length) map.append(el('p', 'zone-empty', state.account.role === 'student' ? 'Темы появятся здесь после работы с ними.' : 'Для этого профиля пока нет данных по темам. Добавьте наблюдение или заметку к занятию.'));
  }
  function displayTimezone() {
    const zone = state.profile?.display_timezone || 'Asia/Tomsk';
    try { new Intl.DateTimeFormat('ru', { timeZone: zone }); return zone; } catch { return 'Asia/Tomsk'; }
  }
  function formatDisplayDate(raw, options = {}) {
    if (!raw) return 'Дата не указана';
    const date = new Date(raw);
    if (Number.isNaN(date.getTime())) return 'Дата не указана';
    // A server calendar-day label is already grouped in learning_timezone.
    const dateOnly = typeof raw === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(raw);
    return new Intl.DateTimeFormat('ru', { day: 'numeric', month: 'short', ...options, timeZone: dateOnly ? 'UTC' : displayTimezone() }).format(date);
  }
  function renderTimezonePreference() {
    const picker = $('#display-timezone'), zone = displayTimezone();
    const browserZone = Intl.DateTimeFormat().resolvedOptions().timeZone;
    for (const [value, label] of [[browserZone, `Часовой пояс устройства – ${browserZone}`], [zone, zone]]) {
      if (value && ![...picker.options].some(option => option.value === value)) picker.add(new Option(label, value));
    }
    picker.value = zone;
    $('#display-timezone-label').textContent = ({ 'Asia/Tomsk': 'Томск', 'Europe/Moscow': 'Москва' })[zone] || zone;
    $('#custom-timezone').hidden = true; $('#custom-timezone-label').hidden = true;
  }
  function safeDate(raw) { return raw ? formatDisplayDate(raw) : 'Недавно'; }
  function renderHistory(rows) {
    const root = $('#history-list'); root.replaceChildren();
    if (!Array.isArray(rows) || !rows.length) { root.append(el('p', 'zone-empty', 'Наблюдений пока нет. Когда появятся первые попытки, здесь будет видна история работы.')); return; }
    rows.slice(0, 8).forEach(row => {
      const item = el('article', 'history-item'), date = el('time', 'history-date', safeDate(row.observed_on || row.created_at || row.date));
      const copy = el('div', 'history-copy'), topic = topicById(row.topic_id), title = topicTitle(topic || row);
      const solved = row.solved === true || row.outcome === 'solved' || row.success === true || ['Выполнено самостоятельно', 'Выполнено с опорой'].includes(row.outcome);
      const support = row.support_level || row.support || (row.outcome === 'Выполнено с опорой' ? 'assisted' : 'independent');
      const supportLabel = ({ independent: 'самостоятельно', hint_question: 'после наводящего вопроса', visual: 'с наглядной опорой', joint: 'при совместной работе', assisted: 'с опорой', not_solved: 'попытка не завершена' })[support] || 'с опорой';
      const outcome = state.account.role === 'student' && row.outcome ? row.outcome : solved ? `решил ${supportLabel}` : supportLabel;
      const heading = el('strong'); heading.append(el('i', `history-mark${solved ? (support === 'independent' ? '' : ' supported') : ' no'}`), document.createTextNode(`${title} – ${outcome}`));
      copy.append(heading); if (row.notes) copy.append(el('p', '', row.notes)); else if (row.task_title || row.task_id) copy.append(el('p', '', row.task_title || row.task_id));
      item.append(date, copy); root.append(item);
    });
  }
  async function loadCatalog() {
    const data = await request('/catalog'); state.topics = normalizeTopics(data); fillTopicOptions();
    if (state.dashboard) { renderDashboard(state.dashboard); renderNextStep(); }
    if (state.account?.role === 'student') renderLearningSession();
  }
  function fillTopicOptions() {
    for (const select of [$('#topic-select'), $('#observation-topic'), $('#lesson-topic-select')]) {
      const previous = select.value; select.replaceChildren();
      const first = document.createElement('option'); first.value = ''; first.textContent = select.id === 'lesson-topic-select' ? 'Выберите тему урока' : 'Выберите тему'; select.append(first);
      const goalId = state.dashboard?.profile?.rag_context?.current_goal?.topic_id;
      const candidates = [...state.topics];
      if (goalId && !candidates.some(t => (t.topic_id || t.id) === goalId)) candidates.unshift({ topic_id: goalId, title: goalId });
      candidates.forEach(t => { const id = t.topic_id || t.id; const option = document.createElement('option'); option.value = id; option.textContent = `${topicTitle(t)}${t.grade ? ` · ${t.grade} класс` : ''}`; select.append(option); });
      if ([...select.options].some(o => o.value === previous)) select.value = previous;
      else if (goalId && select.id === 'topic-select') select.value = goalId;
    }
  }
  async function busy(button, fn) { if (button.disabled) return; const prior = button.textContent; button.disabled = true; button.dataset.prior = prior; try { await fn(); } catch (error) { toast(errorText(error)); } finally { button.disabled = false; button.textContent = button.dataset.prior || prior; delete button.dataset.prior; } }
  function toast(message) { const node = $('#toast'); node.textContent = message; node.classList.add('visible'); clearTimeout(toastTimer); toastTimer = setTimeout(() => node.classList.remove('visible'), 3400); }
  function renderTask(data) {
    state.task = data; const result = data.card || {}; $('#task-result').hidden = false; const root = $('#task-cards'); root.replaceChildren();
    const tasks = Array.isArray(result.tasks) ? result.tasks : Array.isArray(result.items) ? result.items : [];
    if (!tasks.length && data.text_for_child) { const card = el('article', 'task-card'); card.append(el('p', '', data.text_for_child)); root.append(card); }
    tasks.forEach((task, index) => {
      const article = el('article', 'task-card'); article.append(el('span', 'task-number', `Задание ${index + 1}`));
      article.append(el('p', '', task.prompt || task.content || task.task || task.question || 'Задание подготовлено'));
      if (task.hint) article.append(el('p', 'task-source', `Подсказка: ${task.hint}`));
      if ($('#show-answers').checked && (task.answer || task.solution || task.expected_answer)) article.append(el('p', 'task-answer', `Ответ: ${task.answer || task.solution || task.expected_answer}`));
      if (task.source || task.source_file || task.citation) article.append(el('p', 'task-source', `Источник: ${task.source || task.source_file || task.citation}`));
      root.append(article);
    });
    if (data.review_required) root.append(el('p', 'review-note', 'Материал создан как черновик. Учитель проверяет его перед использованием.'));
  }
  function sourceDetails(sources, title = 'Источники', options = {}) {
    const details = el('details', 'memory-sources'); details.append(el('summary', '', `${title} (${sources.length})`));
    sources.forEach(source => {
      const row = el('article', 'memory-source');
      const sourceId = source.source_id || source.turn_id || source.id || '';
      if (sourceId && !options.suppressId) {
        row.id = options.idPrefix ? `${options.idPrefix}-${encodeURIComponent(String(sourceId))}` : memorySourceDomId(sourceId);
        row.tabIndex = -1;
      }
      row.append(el('strong', '', sourceId || 'Источник занятия'));
      const sourceRole = source.role || source.author_role;
      const role = ({ user: 'Ученик', student: 'Ученик', teacher: 'Учитель', assistant: 'Помощник' })[sourceRole] || sourceRole || '';
      row.append(el('small', '', [role, source.topic_id || source.topic_title ? topicTitle(source) : '', safeDate(source.observed_on || source.created_at)].filter(Boolean).join(' · ')));
      if (options.showDialogueContext && source.cited === false) row.append(el('small', '', options.uncitedLabel || 'Связанная запись для проверки исправления; в ссылках черновика не указана.'));
      if (options.showDialogueContext && Array.isArray(source.corrected_by) && source.corrected_by.length) row.append(el('p', 'review-note', `Запись исправлена: ${source.corrected_by.join(', ')}. Сверьте её с исправлениями.`));
      const dialogueContext = options.showDialogueContext && source.dialogue_context;
      if (dialogueContext?.role === 'assistant' && dialogueContext.usage === 'context_only' && typeof dialogueContext.text === 'string') {
        const context = el('div', 'recommendation-dialogue-context');
        context.append(el('small', '', 'Реплика помощника перед ответом ученика'), el('blockquote', 'memory-text', dialogueContext.text), el('small', '', 'Контекст вопроса. Слова помощника не подтверждают результат ученика.'));
        if (dialogueContext.truncated) context.append(el('small', '', 'Показан только конец реплики помощника.'));
        row.append(context);
      }
      if (options.showDialogueContext) row.append(el('small', '', 'Буквальная реплика источника'));
      row.append(el(options.showDialogueContext ? 'blockquote' : 'p', 'memory-text', source.text || source.content || source.quote || 'Текст источника недоступен.'));
      const sessionEndContext = source.session_end_context;
      if (sessionEndContext?.role === 'assistant' && sessionEndContext.usage === 'context_only' && typeof sessionEndContext.text === 'string' && sessionEndContext.text) {
        const context = el('div', 'memory-session-end-context');
        context.append(el('small', '', 'Последняя реплика помощника в занятии'), el('blockquote', 'memory-text', sessionEndContext.text), el('small', '', 'Только контекст разговора. Результат ученика по этой реплике не установлен.'));
        row.append(context);
      }
      if (source.session_end_context_omitted) row.append(el('p', 'review-note', 'Последняя реплика помощника слишком длинная и не включена в память.'));
      if (source.corrects_source_id) row.append(el('small', '', `Исправляет источник ${source.corrects_source_id}. Исходная запись сохранена.`));
      if (options.onCorrection && source.source_id && ['student', 'teacher'].includes(sourceRole)) options.onCorrection(row, source);
      details.append(row);
    });
    return details;
  }
  const memoryTypeLabels = {
    child_error: 'Ошибка ребёнка', child_correction: 'Исправление ребёнка',
    supported_attempt: 'Попытка с помощью', uncertain_observation: 'Неоднозначное наблюдение',
    learning_success: 'Наблюдавшийся успех', unfinished_work: 'Незавершённая работа',
    interest_candidate: 'Кандидат интереса', session_preference_candidate: 'Пожелание к занятию',
    incidental_fact: 'Случайный факт', source_correction: 'Исправление записи памяти',
  };
  const memorySourceDomId = sourceId => `memory-source-${encodeURIComponent(String(sourceId))}`;
  const memoryRelationLabels = {
    corrects_answer: 'исправляет ответ', same_pattern_as: 'тот же тип ошибки, что и',
    supported_by: 'подтверждается', rechecks: 'перепроверяет', response_to: 'ответ на',
    mentioned_again: 'упомянуто снова', related_to: 'связано с', followed_by: 'за этим следует',
  };
  const memoryStatusLabels = {
    candidate: 'кандидат, требует проверки', explicit: 'сказано явно',
    session_only: 'только для текущего занятия', profile_candidate: 'кандидат в профиль',
    episodic_personal_fact: 'отдельный личный эпизод',
    observed: 'наблюдалось', inferred: 'интерпретация', ambiguous: 'неоднозначно',
  };
  function appendEvidence(root, evidence, title, sourceIds) {
    if (!evidence || typeof evidence !== 'object') return;
    const section = el('div', 'memory-evidence');
    section.append(el('small', '', title));
    if (evidence.quote) section.append(el('blockquote', '', evidence.quote));
    const sourceId = evidence.turn_id;
    if (sourceId) {
      if (sourceIds.has(String(sourceId))) {
        const open = el('button', 'text-button', `Открыть реплику ${sourceId}`);
        open.type = 'button';
        open.addEventListener('click', () => {
          const sourceRow = document.getElementById(memorySourceDomId(sourceId));
          if (!sourceRow) return;
          const details = sourceRow.closest('details');
          if (details) details.open = true;
          sourceRow.scrollIntoView({ behavior: 'smooth', block: 'center' });
          sourceRow.focus({ preventScroll: true });
        });
        section.append(open);
      } else section.append(el('small', '', `Источник не загружен: ${sourceId}`));
    }
    root.append(section);
  }
  function recordLabel(record) {
    if (record.record_type) {
      const detail = record.interest || record.preference || record.fact || record.context || record.interpretation;
      return `${memoryTypeLabels[record.record_type] || record.record_type}: ${detail || 'Наблюдение сохранено.'}`;
    }
    return record.claim || record.text || record.summary || record.observation || record.content || 'Запись о занятии';
  }
  function appendMemoryRecords(root, records, sources = []) {
    const sourceIds = new Set((Array.isArray(sources) ? sources : []).map(source => String(source.source_id || source.turn_id || source.id || '')).filter(Boolean));
    records.forEach(record => {
      const row = el('article', 'memory-record');
      if (record.record_type) {
        row.append(el('strong', '', `Тип записи: ${memoryTypeLabels[record.record_type] || record.record_type}`));
        const family = record.record_type === 'interest_candidate' ? 'Интерес ребёнка – кандидат, не устойчивая характеристика.'
          : record.record_type === 'session_preference_candidate' ? 'Пожелание к этому занятию – не интерес и не постоянное свойство.'
            : record.record_type === 'incidental_fact' ? 'Случайный факт – отдельный тип записи, не учебный результат.'
              : record.record_type === 'source_correction' ? 'Исправление ранее сохранённой записи памяти.'
                : ['child_error', 'child_correction', 'supported_attempt', 'uncertain_observation', 'learning_success', 'unfinished_work'].includes(record.record_type) ? 'Учебное наблюдение.'
                  : 'Тип записи не относится к учебным результатам.';
        row.append(el('small', '', family));
        const detail = record.interest || record.preference || record.fact || record.context;
        if (detail) row.append(el('p', '', detail));
      } else row.append(el('p', '', recordLabel(record)));
      if (record.corrects_record_id) row.append(el('small', '', `Исправляет запись ${record.corrects_record_id}. Исходное наблюдение сохранено.`));
      if (record.interpretation) row.append(el('p', '', `Интерпретация: ${record.interpretation}`));
      if (record.interpretation_status) row.append(el('small', '', `Статус интерпретации: ${memoryStatusLabels[record.interpretation_status] || record.interpretation_status}`));
      if (record.claim_status) row.append(el('small', '', `Статус утверждения: ${memoryStatusLabels[record.claim_status] || record.claim_status}`));
      if (record.retention_class) row.append(el('small', '', `Срок хранения: ${memoryStatusLabels[record.retention_class] || record.retention_class}`));
      if (record.interest_operation) row.append(el('small', '', `Операция с интересом: ${({ add: 'добавить', remove: 'убрать', avoid: 'избегать', allow: 'разрешить' })[record.interest_operation] || record.interest_operation}`));
      if (record.support_level && record.support_level !== 'unknown') row.append(el('small', '', `Помощь: ${record.support_level}`));
      if (record.independent_recheck && record.independent_recheck !== 'unknown') row.append(el('small', '', `Перепроверка: ${record.independent_recheck}`));
      const hasLearningType = !record.record_type || ['child_error', 'child_correction', 'supported_attempt', 'uncertain_observation', 'learning_success', 'unfinished_work', 'source_correction'].includes(record.record_type);
      if (hasLearningType && (record.support_level === 'unknown' || record.assistance === 'unknown')) row.append(el('small', '', 'Условия помощи неизвестны.'));
      const ids = Array.isArray(record.evidence) ? record.evidence.map(item => item.turn_id) : (record.evidence_turn_ids || record.source_ids || (record.source_id ? [record.source_id] : []));
      if (Array.isArray(ids) && ids.length) row.append(el('small', '', `Основания: ${ids.join(', ')}`));
      if (Array.isArray(record.evidence)) record.evidence.forEach(item => {
        appendEvidence(row, item, 'Цитата основания', sourceIds);
      });
      else if (record.quote) row.append(el('blockquote', '', record.quote));
      appendEvidence(row, record.support_evidence, 'Цитата: условия помощи', sourceIds);
      appendEvidence(row, record.recheck_evidence, 'Цитата: самостоятельная перепроверка', sourceIds);
      if (Array.isArray(record.links) && record.links.length) {
        const links = el('div', 'memory-evidence');
        links.append(el('small', '', 'Связи с другими записями и репликами'));
        record.links.forEach(link => {
          const relation = memoryRelationLabels[link.relation] || link.relation || 'связь';
          const target = link.target_id || 'цель не указана';
          const line = el('p', '', `${relation} – ${link.target_kind === 'turn' ? 'реплика' : 'запись'} ${target}`);
          if (link.target_kind === 'turn' && sourceIds.has(String(target))) {
            const open = el('button', 'text-button', `Открыть реплику ${target}`); open.type = 'button';
            open.addEventListener('click', () => {
              const sourceRow = document.getElementById(memorySourceDomId(target));
              if (!sourceRow) return;
              const details = sourceRow.closest('details'); if (details) details.open = true;
              sourceRow.scrollIntoView({ behavior: 'smooth', block: 'center' }); sourceRow.focus({ preventScroll: true });
            });
            line.append(' ', open);
          }
          links.append(line);
        });
        row.append(links);
      }
      if (record.use_policy) row.append(el('small', '', `Как использовать: ${record.use_policy}`));
      root.append(row);
    });
  }
  function renderConversationMemory(hierarchy) {
    const root = $('#conversation-memory-cards'); root.replaceChildren();
    const recent = Array.isArray(hierarchy.recent_messages) ? hierarchy.recent_messages : [];
    const appendMessage = (parent, message, fullMessage = false) => {
      const row = el('article', 'memory-record');
      const assistant = message.role === 'assistant';
      row.append(el('small', '', assistant ? 'Помощник – только контекст' : 'Твои слова – рассказ о себе'));
      row.append(el('blockquote', 'memory-text', message.content || message.text || 'Текст недоступен.'));
      if (message.created_at) {
        const time = el('time', 'conversation-message-time', formatDisplayDate(message.created_at, { year:'numeric', hour:'2-digit', minute:'2-digit', second:'2-digit' }));
        time.dateTime = message.created_at; time.title = `${message.created_at} · ${displayTimezone()}`; row.append(time);
      }
      if (message.source_id) row.append(el('small', '', `Источник: ${message.source_id}`));
      if (!fullMessage && message.source_id) {
        const original = el('button', 'text-button', 'Открыть исходную реплику'); original.type = 'button';
        original.addEventListener('click', () => openOwnConversationSource(message.source_id)); row.append(original);
      }
      if (!fullMessage && message.truncated) row.append(el('small', '', 'Выдержка сокращена. Полная переписка сохранена в архиве.'));
      if (assistant) row.append(el('small', '', 'Слова помощника не подтверждают результат ученика.'));
      const status = ({ pending: 'Ответ ещё не завершён.', failed: 'Ответ на эту реплику не был завершён.', unknown_outcome: 'Исход ответа неизвестен.' })[message.delivery_status];
      if (status && !assistant) row.append(el('small', '', status));
      parent.append(row);
    };
    const appendDay = (parent, day) => {
      const group = el('section', 'memory-summary-session');
      group.append(el('h4', '', formatDisplayDate(day.day, { year:'numeric' })));
      const zones = Array.isArray(day.timezones) && day.timezones.length ? day.timezones : [day.timezone || hierarchy.learning_timezone || 'Asia/Tomsk'];
      group.append(el('p', 'review-note', `Учебный день · ${zones.join(', ')}. Источников: ${day.source_count ?? (day.source_ids || []).length}.`));
      const facts = Array.isArray(day.facts) ? day.facts : [];
      facts.forEach(fact => appendMessage(group, fact));
      if (!facts.length) group.append(el('p', 'review-note', 'В этот день нет выбранных выдержек твоих сообщений.'));
      if (day.assistant_context) appendMessage(group, day.assistant_context);
      if (Number(day.omitted_source_count)) group.append(el('p', 'review-note', `В краткую сводку не вошло реплик: ${Number(day.omitted_source_count)}. Они остаются в полной переписке.`));
      parent.append(group);
    };
    const recentCard = el('article', 'memory-summary-card');
    recentCard.append(el('h3', '', 'Последние сообщения'), el('p', 'review-note', `В контексте помощника – до 20 отдельных сообщений из всех твоих бесед. Сейчас показано: ${recent.length}. Полный архив сохраняется без этого ограничения.`));
    if (Number(hierarchy.budget?.omitted_recent_message_count)) recentCard.append(el('p', 'review-note', `Из-за ограничения объёма в контекст не вошло последних сообщений: ${Number(hierarchy.budget.omitted_recent_message_count)}. В архиве они сохранены полностью.`));
    const recentDetails = el('details', 'memory-sources'); recentDetails.append(el('summary', '', `Показать сообщения (${recent.length})`));
    recent.forEach(message => appendMessage(recentDetails, message, true));
    if (!recent.length) recentDetails.append(el('p', 'zone-empty', 'Сообщений пока нет. Можно начать беседу.'));
    recentCard.append(recentDetails); root.append(recentCard);
    const dayCard = el('article', 'memory-summary-card'); dayCard.append(el('h3', '', 'Последний активный день'));
    if (hierarchy.last_day?.available) appendDay(dayCard, hierarchy.last_day);
    else dayCard.append(el('p', 'zone-empty', 'Дней с беседами пока нет. Сводка появится после общения.'));
    root.append(dayCard);
    const week = hierarchy.last_seven_active_days || {}, days = Array.isArray(week.days) ? week.days : [];
    const weekCard = el('article', 'memory-summary-card'); weekCard.append(el('h3', '', 'Последние семь активных дней'), el('p', 'review-note', 'Считаются дни, в которые ты общался с помощником. Перерывы и смена темы не начинают новый учебный день.'));
    if (Number(hierarchy.budget?.omitted_day_count)) weekCard.append(el('p', 'review-note', `В контекст текущего ответа не поместилось сводок дней: ${Number(hierarchy.budget.omitted_day_count)}. Здесь они доступны для просмотра.`));
    if (days.length) {
      weekCard.append(el('p', 'memory-summary-meta', `${formatDisplayDate(week.date_span?.start || days[0].day, { year:'numeric' })} – ${formatDisplayDate(week.date_span?.end || days[days.length - 1].day, { year:'numeric' })} · Дней: ${week.count ?? days.length}`));
      const details = el('details', 'memory-sources'); details.append(el('summary', '', 'Показать сводки дней'));
      days.forEach(day => appendDay(details, day)); weekCard.append(details);
    } else weekCard.append(el('p', 'zone-empty', 'Активных дней пока нет.'));
    const archive = el('button', 'text-button', 'Открыть полную переписку'); archive.type = 'button';
    archive.addEventListener('click', () => {
      $('#own-conversation-history').open = true; loadOwnConversationHistory();
      $('#own-conversation-history').scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
    weekCard.append(archive); root.append(weekCard);
  }
  function maskAssistantQuotes(text) {
    // Keep offsets into the original text, including line breaks inside quotes.
    const parts = [];
    let depth = 0, start = 0, cursor = 0;
    for (const match of text.matchAll(/[«»]/g)) {
      if (match[0] === '«') {
        if (depth === 0) start = match.index;
        depth++;
      } else if (depth && --depth === 0) {
        const end = match.index + 1;
        parts.push(text.slice(cursor, start), 'x'.repeat(end - start));
        cursor = end;
      }
    }
    parts.push(depth ? text.slice(cursor, start) + 'x'.repeat(text.length - start) : text.slice(cursor));
    return parts.join('');
  }
  function appendAssistantInline(parent, text, syntax) {
    const code = /(?<code>(?<!`)`[^`]+`(?!`))/;
    const stars = /(?<stars>(?<!\*)\*{1,2}(?!\*))(?=\S).+?(?<=\S)(?<!\*)\k<stars>(?!\*)/;
    const underscore = /(?<![\p{L}\p{N}_])_(?!_)(?=\S).+?(?<=\S)(?<!_)_(?![\p{L}\p{N}_])/;
    const inline = new RegExp(`${code.source}|${stars.source}|${underscore.source}`, 'gsu');
    let cursor = 0;
    for (const match of syntax.matchAll(inline)) {
      const end = match.index + match[0].length;
      if (cursor < match.index) parent.append(text.slice(cursor, match.index));
      const width = match.groups.stars?.length || 1;
      const body = text.slice(match.index + width, end - width);
      if (match.groups.code) parent.append(el('code', '', body));
      else {
        const emphasis = el(width === 2 ? 'strong' : 'em');
        appendAssistantInline(emphasis, body, syntax.slice(match.index + width, end - width));
        parent.append(emphasis);
      }
      cursor = end;
    }
    if (cursor < text.length) parent.append(text.slice(cursor));
  }
  function renderAssistantReply(text = '') {
    const root = el('div', 'assistant-markdown');
    // The quote guard can splice in arbitrary source text. Its archived replies
    // can be recognized by the headings from local_app/recall_quote_guard.py.
    const quoteGuardReply = /^(?:Вот (?:твоя фраза|мой ответ) дословно(?: \(запись от \d{4}-\d{2}-\d{2}\))?|Нашлось несколько похожих (?:фраз|моих ответов)):/;
    if (quoteGuardReply.test(text)) {
      root.textContent = text;
      return root;
    }

    let paragraph = null, list = null;
    for (const match of maskAssistantQuotes(text).matchAll(/([^\r\n]*)(?:\r\n?|\n|$)/g)) {
      const line = match[1];
      if (!line.trim()) {
        paragraph = list = null;
        continue;
      }
      const heading = /^[ \t]{0,3}#{1,3}[ \t]+/.exec(line);
      const item = /^[ \t]{0,3}(?:[-*•]|(\d{1,9})[.)])[ \t]+/.exec(line);
      const prefixLength = (heading || item)?.[0].length || 0;
      let node;
      if (heading) {
        paragraph = list = null;
        const row = el('p');
        node = el('strong');
        row.append(node);
        root.append(row);
      } else if (item) {
        paragraph = null;
        const tag = item[1] ? 'ol' : 'ul';
        if (list?.localName !== tag) {
          list = el(tag);
          if (item[1]) list.start = Number(item[1]);
          root.append(list);
        }
        node = el('li');
        list.append(node);
      } else {
        list = null;
        if (paragraph) paragraph.append('\n');
        else {
          paragraph = el('p');
          root.append(paragraph);
        }
        node = paragraph;
      }

      const body = text.slice(match.index + prefixLength, match.index + line.length);
      const syntax = line.slice(prefixLength).replace(
        /(?<!`)`[^`]+`(?!`)|\[[^\]]*\]\((?:[^()]|\([^()]*\))*\)/g,
        literal => literal.startsWith('`') ? '`' + 'x'.repeat(literal.length - 2) + '`' : 'x'.repeat(literal.length)
      );
      appendAssistantInline(node, body, syntax);
    }
    return root;
  }
  function ownArchiveCurrent(view) {
    return view && view === ownArchiveViews.get(state.learnerId) && view.token === state.token && view.revision === state.viewRevision && state.account?.role === 'student';
  }
  function renderOwnConversationHistory() {
    const view = ownArchiveViews.get(state.learnerId);
    if (!ownArchiveCurrent(view)) return;
    $('#own-conversation-history-status').textContent = view.error || (view.loading ? 'Загружаем переписку…' : view.messages.length ? `Загружено сообщений: ${view.messages.length}. Часовой пояс: ${displayTimezone()}.` : 'Сообщений пока нет.');
    $('#refresh-own-conversation-history').disabled = !!view.loading;
    $('#older-own-conversation-history').hidden = !view.next;
    $('#older-own-conversation-history').disabled = !!view.loading;
    const log = $('#own-conversation-history-log'); log.replaceChildren();
    view.messages.forEach(message => {
      const row = el('article', `chat-bubble ${message.role === 'user' ? 'user' : 'assistant'}`);
      row.id = `own-source-${encodeURIComponent(String(message.source_id))}`; row.tabIndex = -1;
      const text = message.content || message.text;
      row.append(el('small', 'field-hint', message.role === 'user' ? 'Ты' : 'Помощник'),
        message.role === 'assistant' ? renderAssistantReply(text) : el('p', 'memory-text', text));
      if (message.created_at) {
        const time = el('time', 'conversation-message-time', formatDisplayDate(message.created_at, { year:'numeric', hour:'2-digit', minute:'2-digit', second:'2-digit' }));
        time.dateTime = message.created_at; time.title = `${message.created_at} · ${displayTimezone()}`; row.append(time);
      }
      row.append(el('small', 'field-hint', `Источник: ${message.source_id}`));
      if (message.activity_day) row.append(el('small', 'field-hint', `Учебный день: ${formatDisplayDate(message.activity_day, { year:'numeric' })} · ${message.activity_timezone || 'Asia/Tomsk'}`));
      const status = message.role === 'user' && ({ pending:'Ответ ещё не завершён.', unknown_outcome:'Исход ответа неизвестен.', failed:'Ответ на эту реплику не был завершён.' })[message.delivery_status];
      if (status) row.append(el('small', 'field-hint', status));
      log.append(row);
    });
  }
  async function loadOwnConversationHistory(older = false, refresh = false) {
    const learnerId = state.learnerId;
    if (!learnerId || state.account?.role !== 'student' || !state.features.conversation_memory) return null;
    let view = ownArchiveViews.get(learnerId);
    if (!ownArchiveCurrent(view) || refresh) {
      view = { learnerId, token:state.token, revision:state.viewRevision, messages:[], next:null, loaded:false };
      ownArchiveViews.set(learnerId, view);
    }
    if (view.loading) { await view.loadingFinished; return ownArchiveCurrent(view) ? view : null; }
    if (older && !view.next) return view;
    if (view.loaded && !older) { renderOwnConversationHistory(); return view; }
    const before = older ? view.next : null, params = new URLSearchParams({ limit:'50' });
    if (before) params.set('before_source_order', String(before));
    view.loading = true; view.error = '';
    let finishLoading; view.loadingFinished = new Promise(resolve => { finishLoading = resolve; });
    renderOwnConversationHistory();
    try {
      const data = await request(`/learners/${encodeURIComponent(learnerId)}/conversation-history?${params}`);
      if (!ownArchiveCurrent(view)) return null;
      const next = data.next_before_source_order;
      if (data.learner_id !== learnerId || !Array.isArray(data.messages) || data.messages.length > 100 ||
          !data.messages.every(message => typeof message?.source_id === 'string' && ['user','assistant'].includes(message.role) && typeof (message.content || message.text) === 'string') ||
          !(next === null || Number.isSafeInteger(next) && next > 0 && (!before || next < before))) throw new Error('Не удалось прочитать страницу переписки. Обнови её и попробуй ещё раз.');
      const known = new Set(view.messages.map(message => message.source_id));
      const messages = data.messages.filter(message => !known.has(message.source_id));
      view.messages = older ? [...messages, ...view.messages] : messages;
      view.next = next; view.loaded = true;
    } catch (error) { if (ownArchiveCurrent(view)) view.error = `Не удалось загрузить переписку. ${errorText(error)}`; }
    finally { if (ownArchiveCurrent(view)) { view.loading = false; renderOwnConversationHistory(); } finishLoading(); }
    return ownArchiveCurrent(view) ? view : null;
  }
  async function openOwnConversationSource(sourceId) {
    $('#own-conversation-history').open = true;
    let view = await loadOwnConversationHistory();
    while (ownArchiveCurrent(view) && !view.error && !view.loading && !view.messages.some(message => message.source_id === sourceId) && view.next) view = await loadOwnConversationHistory(true);
    if (!ownArchiveCurrent(view)) return;
    if (view.error) return;
    const source = document.getElementById(`own-source-${encodeURIComponent(String(sourceId))}`);
    if (source) { source.scrollIntoView({ behavior:'smooth', block:'center' }); source.focus({ preventScroll:true }); }
    else $('#own-conversation-history-status').textContent = 'Исходная реплика не найдена в доступной переписке. Обнови память бесед.';
  }
  async function loadConversationMemory() {
    const learnerId = state.learnerId, token = state.token, revision = state.viewRevision;
    if (!learnerId || state.account?.role !== 'student' || !state.features.conversation_memory) return;
    const view = {}; conversationViews.set(learnerId, view);
    const current = () => token === state.token && revision === state.viewRevision && learnerId === state.learnerId && conversationViews.get(learnerId) === view;
    $('#conversation-memory-section').hidden = false;
    if (state.features.conversation_memory_in_responses === false) {
      // Summaries are derived memory and stay off; the full history below keeps working.
      $('#conversation-memory-cards').replaceChildren();
      $('#conversation-memory-status').textContent = 'История сохраняется и доступна тебе. Память выключена – сводки не составляются, из переписки помощник учитывает только текущее сообщение.';
      return;
    }
    $('#conversation-memory-status').textContent = 'Обновляем память твоих бесед…';
    try {
      const data = await request(`/learners/${encodeURIComponent(learnerId)}/conversation-memory`);
      if (!current()) return;
      view.hierarchy = data.hierarchy || data;
      renderConversationMemory(view.hierarchy);
      $('#conversation-memory-status').textContent = `Беседы объединяются по учебным дням (${view.hierarchy.learning_timezone || 'Asia/Tomsk'}). Часовой пояс отображения: ${displayTimezone()}.`;
    } catch (error) { if (current()) $('#conversation-memory-status').textContent = `Не удалось обновить память бесед. ${errorText(error)} Обычный чат остаётся доступен.`; }
  }
  function currentDailyCheckin(view) {
    return view && view === dailyCheckins.get(state.learnerId) && view.token === state.token && view.revision === state.viewRevision && state.account?.role === 'student';
  }
  function renderDailyCheckin() {
    const view = dailyCheckins.get(state.learnerId), card = $('#daily-checkin');
    const active = state.learningSessionsByLearner.get(state.learnerId);
    const visible = currentDailyCheckin(view) && view.data?.available && ['offered', 'shown'].includes(view.data.status) && active?.session_mode !== 'autonomous_division';
    card.hidden = !visible;
    if (!visible) { checkinObserver?.disconnect(); return; }
    if (card.dataset.checkinId !== view.data.checkin_id) {
      card.dataset.checkinId = view.data.checkin_id; $('#daily-checkin-answer').value = '';
    }
    $('#daily-checkin-question').textContent = view.data.text;
    $('#daily-checkin-status').textContent = view.error || '';
    $('#answer-daily-checkin').disabled = !!state.pendingMessages.get(state.learnerId) || recoveryBlocksMessages() || !!view.skipping;
    $('#skip-daily-checkin').disabled = !!view.skipping;
    if (view.data.status === 'offered' && !view.showing) {
      checkinObserver?.disconnect();
      if (typeof IntersectionObserver === 'function') {
        checkinObserver = new IntersectionObserver(entries => {
          if (entries.some(entry => entry.isIntersecting) && document.visibilityState !== 'hidden') markDailyCheckinShown(view);
        }, { threshold: 0.1 });
        checkinObserver.observe(card);
      }
    }
  }
  async function markDailyCheckinShown(view, explicitAnswer = false) {
    if (!currentDailyCheckin(view)) return false;
    if (view.data.status === 'shown') return true;
    if (view.showing) return view.showing;
    if (!explicitAnswer && $('#daily-checkin').hidden) return false;
    const active = state.learningSessionsByLearner.get(state.learnerId);
    const body = active?.status === 'active' ? { learning_session_id: active.learning_session_id } : {};
    view.showing = (async () => {
      try {
        const data = await request(`/learners/${encodeURIComponent(view.learnerId)}/checkin/${encodeURIComponent(view.data.checkin_id)}/shown`, { method:'POST', body });
        if (!currentDailyCheckin(view)) return false;
        if (view.skipping || ['skipped', 'answered'].includes(view.data.status)) return false;
        view.data = data.checkin || data; view.error = '';
        checkinObserver?.disconnect(); renderDailyCheckin(); return view.data.status === 'shown';
      } catch (error) {
        if (currentDailyCheckin(view)) { view.error = `Не удалось сохранить показ вопроса. ${errorText(error)}`; renderDailyCheckin(); }
        return false;
      } finally { view.showing = null; }
    })();
    return view.showing;
  }
  async function loadDailyCheckin() {
    const learnerId = state.learnerId, token = state.token, revision = state.viewRevision;
    if (!learnerId || state.account?.role !== 'student' || !state.features.daily_checkin) return;
    const view = { learnerId, token, revision }; dailyCheckins.set(learnerId, view);
    const active = state.learningSessionsByLearner.get(learnerId);
    const query = active?.status === 'active' ? `?${new URLSearchParams({ learning_session_id:active.learning_session_id })}` : '';
    try {
      const data = await request(`/learners/${encodeURIComponent(learnerId)}/checkin${query}`);
      if (!currentDailyCheckin(view)) return;
      view.data = data.checkin || data; renderDailyCheckin();
    } catch { if (currentDailyCheckin(view)) $('#daily-checkin').hidden = true; }
  }
  function renderSessionSummaries(data) {
    const root = $('#memory-summaries');
    root.replaceChildren();
    const summaries = data.session_summaries || {};
    const allSources = new Map([...(data.sources || []), ...(data.personal_graph_sources || []), ...(data.session_summary_sources || [])]
      .map(source => [String(source.source_id), source]));
    const dateLabel = value => formatDisplayDate(value, { year: 'numeric' });
    for (const [key, title] of [['last_session', 'Последнее занятие'], ['last_seven_sessions', 'Последние семь занятий']]) {
      const summary = summaries[key] || {}, sessions = Array.isArray(summary.sessions) ? summary.sessions : [];
      const card = el('article', 'memory-summary-card'); card.setAttribute('aria-label', title);
      card.append(el('h3', '', title));
      if (!summary.available || !sessions.length) {
        card.append(el('p', 'zone-empty', 'Завершённых занятий пока нет. Сводка появится после завершения первого занятия.'));
        root.append(card); continue;
      }
      const start = dateLabel(summary.date_span?.start), end = dateLabel(summary.date_span?.end);
      card.append(el('p', 'memory-summary-meta', `${start === end ? start : `${start} – ${end}`} · Занятий: ${summary.count ?? sessions.length} · Источников: ${summary.selected_source_count ?? 0}`));
      card.append(el('p', 'review-note', 'Краткие выдержки из сохранённых реплик. Роль автора и исправления сохранены. Это не оценка навыков ученика.'));
      const relevantIds = new Set(), correctedBy = new Map();
      sessions.forEach(session => (session.facts || []).forEach(fact => {
        relevantIds.add(String(fact.source_id));
        const chain = Array.isArray(fact.correction_chain) ? fact.correction_chain : [];
        chain.forEach((item, index) => {
          relevantIds.add(String(item.source_id));
          if (chain[index + 1]) correctedBy.set(String(item.source_id), [chain[index + 1].source_id]);
        });
      }));
      const originals = [...relevantIds].map(id => allSources.get(id)).filter(Boolean)
        .map(source => correctedBy.has(String(source.source_id)) ? { ...source, corrected_by: correctedBy.get(String(source.source_id)) } : source);
      const prefix = `summary-source-${key}`;
      const originalDetails = originals.length ? sourceDetails(originals, 'Исходные реплики и исправления сводки', { showDialogueContext: true, idPrefix: prefix }) : null;
      sessions.forEach(session => {
        const group = el('section', 'memory-summary-session');
        group.append(el('h4', '', `${dateLabel(session.completed_at)} · ${topicTitle(session)}`));
        if (session.learning_session_id) {
          const button = el('button', 'text-button', 'Итоги занятия');
          button.type = 'button';
          button.setAttribute('aria-controls', 'lesson-processing-panel');
          button.addEventListener('click', () => busy(button, () => showLessonProcessing(session.learning_session_id)));
          group.append(button);
        }
        const facts = Array.isArray(session.facts) ? session.facts : [];
        if (!facts.length) group.append(el('p', 'review-note', 'Отобранных наблюдений нет.'));
        facts.forEach(fact => {
          const row = el('article', 'memory-record');
          const role = ({ student: 'Ученик', teacher: 'Учитель', assistant: 'Помощник' })[fact.role] || 'Автор не указан';
          const kind = ({ correction: 'исправление записи', uncertainty: 'упоминание неуверенности', interest: 'упоминание интереса' })[fact.kind];
          row.append(el('small', '', [role, kind].filter(Boolean).join(' · ')), el('blockquote', 'memory-text', fact.text || 'Текст выдержки недоступен.'));
          if (fact.kind_origin === 'lexical_heuristic' || ['interest', 'uncertainty'].includes(fact.kind)) row.append(el('small', '', 'Автоматическая метка по словам. Проверьте смысл исходной реплики.'));
          if (fact.truncated) row.append(el('small', '', 'Выдержка сокращена. Полный текст доступен в исходной реплике.'));
          const chain = Array.isArray(fact.correction_chain) ? fact.correction_chain : [];
          if (chain.length) row.append(el('p', 'review-note', `Цепочка исправлений: ${chain.map(item => `${item.source_id}${item.status === 'superseded' ? ' (заменена)' : ' (текущая)'}`).join(' → ')}. Предыдущие записи сохранены в исходниках.`));
          row.append(el('small', '', `Источник: ${fact.source_id}`));
          if (allSources.has(String(fact.source_id))) {
            const open = el('button', 'text-button', 'Открыть исходную реплику'); open.type = 'button';
            open.addEventListener('click', () => {
              originalDetails.open = true;
              const source = document.getElementById(`${prefix}-${encodeURIComponent(String(fact.source_id))}`);
              if (source) { source.scrollIntoView({ behavior: 'smooth', block: 'center' }); source.focus({ preventScroll: true }); }
            });
            row.append(open);
          } else row.append(el('small', '', 'Полный источник не загружен. Обновите память, чтобы проверить исходную реплику.'));
          group.append(row);
        });
        if (session.ending?.text) {
          const context = el('div', 'memory-session-end-context');
          context.append(el('small', '', 'Последний сохранённый ответ помощника – только контекст'), el('blockquote', 'memory-text', session.ending.text), el('small', '', 'Слова помощника не подтверждают результат ученика.'));
          if (session.ending.truncated) context.append(el('small', '', 'Контекст сокращён.'));
          group.append(context);
        }
        card.append(group);
      });
      if (originalDetails) card.append(originalDetails);
      if (Number(summary.omitted_source_count)) card.append(el('p', 'review-note', `В краткую сводку не вошло реплик: ${Number(summary.omitted_source_count)}. Проверьте историю занятий для полного контекста.`));
      root.append(card);
    }
  }
  async function loadMemory() {
    const learnerId = state.learnerId, viewRevision = state.viewRevision, topic = $('#topic-select').value, sessionToken = state.token;
    if (!learnerId || state.account?.role !== 'teacher') return;
    const memoryViewRevision = ++state.memoryViewRevision;
    const currentSelection = () => sessionToken === state.token && learnerId === state.learnerId && viewRevision === state.viewRevision && topic === $('#topic-select').value && state.account?.role === 'teacher';
    const currentView = () => currentSelection() && memoryViewRevision === state.memoryViewRevision;
    $('#memory-status').textContent = 'Загружаем источники и версии памяти…';
    const summaryRoot = $('#memory-summaries'); if (summaryRoot) summaryRoot.replaceChildren();
    try {
      const memoryParams = new URLSearchParams();
      if (topic) memoryParams.set('topic_id', topic);
      if (state.features.personal_graph || state.features.personal_memory) memoryParams.set('include_personal_graph_snapshot', 'true');
      const memoryQuery = memoryParams.toString();
      const data = await request(`/learners/${encodeURIComponent(learnerId)}/memory${memoryQuery ? `?${memoryQuery}` : ''}`);
      if (!currentView()) return;
      const root = $('#memory-history'); root.replaceChildren();
      const sources = Array.isArray(data.sources) ? data.sources : [], versions = Array.isArray(data.versions) ? data.versions : [];
      if (data.session_summaries) renderSessionSummaries(data);
      $('#memory-status').textContent = `Версия профиля ${data.revision ?? '–'}. ${data.human_reviewed ? 'Содержание просмотрено преподавателем.' : 'Содержание памяти требует просмотра преподавателем.'}`;
      const correctionStatus = status => ({
        queued: 'Исправление сохранено. Обновление памяти в очереди.',
        pending: 'Исправление сохранено. Обновление памяти в очереди.',
        running: 'Исправление сохранено. Память обновляется.',
        completed: 'Исправление сохранено. Обновление памяти завершено. Проверьте обновлённую версию памяти.',
        succeeded: 'Исправление сохранено. Обновление памяти завершено. Проверьте обновлённую версию памяти.',
        failed: 'Исправление сохранено. Обновить память не удалось. Автоматического повторного запуска не будет.',
        cancelled: 'Исправление сохранено. Обновление памяти отменено. Автоматического повторного запуска не будет.',
        missing_job: 'Исправление сохранено. Сервер не вернул идентификатор обновления памяти. Обновите список позже.',
        unknown_outcome: 'Исправление сохранено. Исход обновления памяти неизвестен. Автоматического повторного запуска не будет.',
        outcome_unknown: 'Исправление сохранено. Исход обновления памяти неизвестен. Автоматического повторного запуска не будет.',
        unknown: 'Исправление сохранено. Исход обновления памяти неизвестен. Автоматического повторного запуска не будет.',
      })[status] || 'Исправление сохранено. Состояние обновления памяти ещё не проверено.';
      state.memoryCorrectionJobs.forEach(job => {
        if (job.learnerId !== learnerId || (topic && job.topic !== topic)) return;
        const panel = el('article', 'memory-record memory-correction-job');
        panel.append(el('small', '', `Исправление источника ${job.sourceId}`));
        const status = el('p', 'review-note', job.statusText || correctionStatus(job.status)); status.setAttribute('role', 'status'); panel.append(status);
        if (job.job_id) {
          const check = el('button', 'button secondary', 'Проверить обновление памяти'); check.type = 'button';
          check.addEventListener('click', () => busy(check, async () => {
            if (!currentView()) return;
            status.textContent = 'Исправление сохранено. Проверяем состояние обновления памяти…';
            try {
              const result = await request(`/memory/jobs/${encodeURIComponent(job.job_id)}`);
              if (!currentView()) return;
              job.status = result.status || 'unknown'; job.statusText = correctionStatus(job.status); status.textContent = job.statusText;
              if (['completed', 'succeeded'].includes(job.status)) {
                const refreshed = await loadMemory();
                if (currentSelection() && refreshed?.generation === state.memoryViewRevision) $('#memory-status').textContent = `${job.statusText}${refreshed.rendered ? '' : ' Не удалось обновить список памяти. Нажмите «Обновить».'}`;
              }
            } catch (error) {
              if (currentView()) { job.statusText = `Исправление сохранено. Проверить обновление памяти не удалось. ${errorText(error)}`; status.textContent = job.statusText; }
            }
          })); panel.append(check);
        }
        root.append(panel);
      });
      if (!sources.length && !versions.length) root.append(el('p', 'zone-empty', 'Завершённых занятий пока нет. Источники появятся после сохранения занятия или диалога.'));
      versions.forEach(version => {
        const sourceMemory = ['personal_memory', 'personal_graph'].includes(version.method);
        const personalMemory = version.method === 'personal_memory';
        const previousSnapshot = version.can_confirm_previous_snapshot === true && Number.isSafeInteger(data.source_revision);
        const details = el('details', 'memory-version');
        if (version.approved && version.context?.snapshot_review?.refresh_required) details.open = true;
        const names = { tail: 'Последние занятия', profile_only: 'Профиль', summary: 'Сводка', structured: 'Структурированная память', structured_v2: 'Типизированная память V2', personal_memory: 'Персональная память – комбинированный поиск', personal_graph: 'Персональный граф – эксперимент' };
        details.append(el('summary', '', `${topicTitle(version)} · ${names[version.method] || 'Память'} · ${safeDate(version.created_at)}${version.stale ? ' · требует обновления' : ''}${version.approved ? ' · подтверждена' : ' · черновик'}`));
        const memory = version.state || version.memory || version.payload || version;
        if (previousSnapshot) details.append(el('p', 'review-note', 'После подготовки этой версии ребёнок написал новые сообщения. Они сохранены, но не входят в показанный снимок. Можно подтвердить только проверенную версию и подготовить обновление отдельно.'));
        if (version.approved && version.context?.snapshot_review?.refresh_required) {
          details.append(el('p', 'review-note', 'Эта версия подтверждена без новых сообщений. Подготовьте новую версию памяти и проверьте её отдельно; если занятие ещё идёт, сначала завершите его.'));
          const refresh = el('button', 'button secondary', 'Подготовить новую версию памяти'); refresh.type = 'button';
          refresh.addEventListener('click', () => busy(refresh, async () => {
            if (!currentView()) return;
            const pending = state.nextStepsByLearner.get(learnerId);
            if (pending?.submitting || pending?.job_id && !pending.finished) { toast('Обновление уже находится в очереди.'); return; }
            if (!version.topic_id) throw new Error('У версии памяти не указана тема.');
            const submitting = { submitting:true, statusText:'Ставим обновление памяти в очередь…' }, token = state.token;
            state.nextStepsByLearner.set(learnerId, submitting);
            let job;
            try { job = await request(`/learners/${encodeURIComponent(learnerId)}/next-step`, {
              method: 'POST', body: { topic_id: version.topic_id, method: version.method }
            }); } catch (error) {
              if (state.token === token && state.nextStepsByLearner.get(learnerId) === submitting) {
                if (pending) state.nextStepsByLearner.set(learnerId, pending); else state.nextStepsByLearner.delete(learnerId);
              }
              throw error;
            }
            if (state.token !== token) return;
            state.nextStepsByLearner.set(learnerId, { job_id: job.job_id, topic_id: version.topic_id,
              method: version.method, statusText: 'Обновление памяти в очереди.' });
            if (viewRevision !== state.viewRevision) return;
            renderNextStep(); pollNextStep(learnerId, job.job_id, viewRevision);
            toast('Обновление памяти поставлено в очередь.');
          }));
          details.append(refresh);
        }
        const records = memory.records || version.records || [];
        if (memory.record_schema_version === 2 || version.context?.record_schema_version === 2) details.append(el('p', 'review-note', 'Черновик V2 разделяет учебные наблюдения, кандидаты интереса, пожелания к занятию и случайные факты. Эти записи не обновляют карточку навыков и не передаются в чат.'));
        if (Array.isArray(records)) appendMemoryRecords(details, records, sources);
        if (Array.isArray(version.context?.extraction_warnings) && version.context.extraction_warnings.length) details.append(el('p', 'review-note', `Часть кандидатов памяти отклонена контрактом (${version.context.extraction_warnings.length}). Они не переданы модели следующего шага; проверьте исходные реплики.`));
        appendSelectionWarnings(details, version.context?.selection_warnings);
        if (Array.isArray(version.context?.selection_events) && version.context.selection_events.some(event => event.event === 'record_skipped')) details.append(el('p', 'review-note', 'Часть записей не поместилась в контекст следующего шага. Они остаются в версии памяти; проверьте основания выше.'));
        const text = memory.summary || memory.text || version.context?.text || version.context_text;
        if (sourceMemory && Array.isArray(version.context?.sources)) {
          details.append(el('p', 'review-note', `Выбрано реплик: ${version.context.sources.length}. Проверьте их и контекст в списке ниже.`));
        } else if (!sourceMemory && typeof text === 'string' && text) {
          details.append(el('p', 'memory-text', text));
        }
        if (Array.isArray(version.context?.selection_events) && version.context.selection_events.some(event => event.event === 'source_correction_group_skipped')) details.append(el('p', 'review-note', 'Исходная запись и исправления не поместились в выбранную память. Эта связка не будет передана помощнику.'));
        if (Array.isArray(version.context?.selection_events) && version.context.selection_events.some(event => event?.event === 'session_end_context_group_skipped')) details.append(el('p', 'review-note', 'Контекст последней реплики помощника не поместился в выбранную память и не будет передан помощнику.'));
        if (Array.isArray(version.context?.selection_events) && version.context.selection_events.some(event => event?.event === 'session_end_context_omitted')) details.append(el('p', 'review-note', 'Последняя реплика помощника слишком длинная и не включена в память. Контекст этой реплики недоступен.'));
        if (version.context?.interest_extraction?.status === 'failed') details.append(el('p', 'review-note', 'Учебная память готова. Интересы из разговора извлечь не удалось.'));
        if (sourceMemory && Number(data.personal_graph_hidden_correction_count) > 0) {
          details.append(el('p', 'review-note', `${personalMemory ? 'Снимок памяти' : 'Снимок графа'} не содержит исправления без доступных исходных реплик: ${Number(data.personal_graph_hidden_correction_count)}. Они сохранены в общем списке памяти.`));
        }
        if (sourceMemory && Array.isArray(version.context?.sources)) {
          const sourceAccess = version.context.source_access || {};
          const fullArchiveApproved = version.approved && sourceAccess.mode === 'full_archive';
          if (fullArchiveApproved) {
            details.append(el('p', 'review-note', version.stale
              ? (personalMemory ? 'Разрешённый снимок памяти устарел. Помощник не использует его; после изменений нужна новая версия и новое подтверждение.' : 'Разрешённый снимок исходников графа устарел. Чат не использует его; после изменений нужна новая версия и новое подтверждение.')
              : (personalMemory ? 'Подтверждение разрешило помощнику искать исходные реплики и использовать сводки в пределах просмотренного снимка памяти. Выбранные при подготовке черновика совпадения перечислены ниже.' : 'Подтверждение разрешило чату искать исходные реплики во всём доступном снимке графа. Выбранные при подготовке черновика совпадения перечислены ниже.')));
            if (!version.stale) {
              const archiveButton = el('button', 'button secondary', personalMemory ? 'Показать разрешённый снимок исходников памяти' : 'Показать разрешённый снимок исходников графа'); archiveButton.type = 'button';
              const archiveStatus = el('p', 'review-note'); archiveStatus.setAttribute('role', 'status');
              const archivePreview = el('div', 'memory-archive-preview');
              archiveButton.addEventListener('click', () => busy(archiveButton, async () => {
                if (!currentView()) return;
                archiveStatus.textContent = 'Загружаем разрешённый снимок…';
                archivePreview.replaceChildren();
                try {
                  const archiveData = await request(`/learners/${encodeURIComponent(learnerId)}/memory?include_personal_graph_snapshot=true`);
                  if (!currentView()) return;
                  const archiveSources = Array.isArray(archiveData.personal_graph_sources) ? archiveData.personal_graph_sources : [];
                  const allowedIds = Array.isArray(sourceAccess.source_ids) ? sourceAccess.source_ids : [];
                  const visibleIds = archiveSources.map(source => String(source.source_id || '')).filter(Boolean);
                  const sameIds = allowedIds.length === visibleIds.length
                    && allowedIds.every(id => visibleIds.includes(id))
                    && visibleIds.every(id => allowedIds.includes(id));
                  if (!sameIds || !sourceAccess.snapshot_fingerprint
                      || archiveData.personal_graph_snapshot_fingerprint !== sourceAccess.snapshot_fingerprint) {
                    archiveStatus.textContent = 'Снимок больше не совпадает с разрешённой версией. Чат не использует изменённую историю.';
                    return;
                  }
                  const fullHistory = sourceDetails(archiveSources, personalMemory ? 'Разрешённые исходники памяти' : 'Разрешённые исходники графа',
                    { showDialogueContext: true, suppressId: true });
                  fullHistory.open = true;
                  archivePreview.append(fullHistory);
                  const hiddenCorrections = Number(archiveData.personal_graph_hidden_correction_count) || 0;
                  archiveStatus.textContent = `Показан тот же снимок исходников ${personalMemory ? 'памяти' : 'графа'}, который разрешён этой версии памяти.${hiddenCorrections ? ` Скрыто исправлений без доступной цепочки исходников: ${hiddenCorrections}.` : ''}`;
                } catch (error) {
                  if (currentView()) archiveStatus.textContent = `Не удалось загрузить разрешённый снимок. ${errorText(error)}`;
                }
              }));
              details.append(archiveButton, archiveStatus, archivePreview);
            }
          } else {
            details.append(el('p', 'review-note', personalMemory ? (version.approved ? 'Помощнику доступны только выбранные реплики и сводки в пределах подтверждённого доступа.' : 'После подтверждения помощнику будут доступны только показанные ниже реплики и сводки в пределах выбранного доступа.') : 'В экспериментальном чате доступны только показанные ниже реплики. Проверьте их перед подтверждением.'));
          }
          details.append(el('p', 'review-note', 'Заметка и диалог могут описывать одно событие. Проверьте условия помощи и автора вопроса по исходным репликам.'));
          const dialogue = new Map((version.context.dialogue_context || []).map(row => [row.source_id, row]));
          const endings = new Map((version.context.session_end_context || []).map(row => [row.source_id, row]));
          const reviewedSources = version.context.sources.map(source => ({...source, dialogue_context: dialogue.get(source.source_id), session_end_context: endings.get(source.source_id)}));
          const reviewedDetails = sourceDetails(reviewedSources, personalMemory ? 'Реплики для персональной памяти' : 'Реплики для экспериментального чата', {showDialogueContext: true});
          reviewedDetails.open = !version.approved;
          details.append(reviewedDetails);
        }
        const canApprove = version.version_id && (version.method === 'tail' || (version.method === 'personal_graph' && state.features.personal_graph) || (personalMemory && state.features.personal_memory !== false)) && !version.approved && (!version.stale || previousSnapshot);
        let fullArchiveCheckbox = null, fullArchiveReviewedCheckbox = null, fullArchiveFingerprint = null;
        const accessReviewInputs = [];
        if (sourceMemory && previousSnapshot) details.append(el('p', 'review-note', 'Полный архив сейчас нельзя разрешить по старому снимку. Подтверждение охватит только уже показанные реплики.'));
        if (sourceMemory && canApprove && !previousSnapshot) {
          const accessPanel = el('section', 'memory-record');
          accessPanel.append(el('h4', '', personalMemory ? 'Доступ помощника к персональной памяти' : 'Источники для экспериментального чата'));
          accessPanel.append(el('p', 'review-note', personalMemory ? 'По умолчанию помощник получит только выбранные реплики. Можно отдельно просмотреть и разрешить весь доступный снимок завершённых занятий, включая другие темы и сводки.' : 'По умолчанию чат сможет выбирать только показанные выше реплики. Можно отдельно открыть и разрешить все исходники персонального графа по завершённым занятиям ребёнка, включая другие темы.'));
          accessPanel.append(el('p', 'review-note', 'К ответу ученика прикладывается до 600 символов предыдущей реплики помощника. Финальная реплика помощника доступна только для последнего завершённого занятия по теме и только если она не длиннее 1200 символов. Это не полный протокол реплик помощника.'));
          const previewButton = el('button', 'button secondary', personalMemory ? 'Показать весь доступный снимок исходников памяти' : 'Показать весь доступный снимок исходников графа'); previewButton.type = 'button';
          const accessStatus = el('p', 'review-note'); accessStatus.setAttribute('role', 'status');
          const previewRoot = el('div', 'memory-archive-preview');
          const reviewed = el('input'); reviewed.type = 'checkbox'; reviewed.disabled = true;
          fullArchiveReviewedCheckbox = reviewed;
          const reviewedLabel = el('label', 'check-line');
          reviewedLabel.append(reviewed, el('span', '', 'Я просмотрел(а) все исходные реплики и заметки в снимке, а также доступные выдержки связанного контекста и исправления.'));
          fullArchiveCheckbox = el('input'); fullArchiveCheckbox.type = 'checkbox'; fullArchiveCheckbox.disabled = true;
          const fullArchiveLabel = el('label', 'check-line');
          fullArchiveLabel.append(fullArchiveCheckbox, el('span', '', personalMemory ? 'Разрешить помощнику искать исходные реплики и использовать сводки в пределах всего просмотренного снимка памяти.' : 'Разрешить чату искать подтверждающие исходные реплики во всём этом снимке графа.'));
          accessReviewInputs.push(reviewed, fullArchiveCheckbox);
          reviewed.addEventListener('change', () => {
            if (!reviewed.checked) fullArchiveCheckbox.checked = false;
            fullArchiveCheckbox.disabled = !reviewed.checked;
          });
          previewButton.addEventListener('click', () => busy(previewButton, async () => {
            if (!currentView()) return;
            accessStatus.textContent = personalMemory ? 'Загружаем снимок исходников памяти…' : 'Загружаем снимок исходников графа…';
            reviewed.checked = false; reviewed.disabled = true;
            fullArchiveCheckbox.checked = false; fullArchiveCheckbox.disabled = true;
            previewRoot.replaceChildren(); fullArchiveFingerprint = null;
            try {
              const archiveData = await request(`/learners/${encodeURIComponent(learnerId)}/memory?include_personal_graph_snapshot=true`);
              if (!currentView()) return;
              const archiveSources = Array.isArray(archiveData.personal_graph_sources) ? archiveData.personal_graph_sources : [];
              const expectedIds = Array.isArray(version.state?.source_ids) ? version.state.source_ids : [];
              const visibleIds = archiveSources.map(source => String(source.source_id || '')).filter(Boolean);
              const sameIds = expectedIds.length === visibleIds.length
                && expectedIds.every(id => visibleIds.includes(id))
                && visibleIds.every(id => expectedIds.includes(id));
              const fingerprint = archiveData.personal_graph_snapshot_fingerprint;
              const expectedFingerprint = version.state?.archive_snapshot_fingerprint;
              if (!sameIds || !fingerprint || fingerprint !== expectedFingerprint
                  || archiveData.revision !== data.revision || archiveData.source_revision !== data.source_revision) {
                accessStatus.textContent = 'Снимок изменился или не совпадает с этой версией. Обновите список памяти и создайте новый черновик.';
                return;
              }
              fullArchiveFingerprint = fingerprint;
              const fullHistory = sourceDetails(archiveSources, personalMemory ? 'Доступные исходники памяти' : 'Доступные исходники графа', { showDialogueContext: true, suppressId: true });
              fullHistory.open = true;
              previewRoot.append(fullHistory);
              reviewed.disabled = false;
              const hiddenCorrections = Number(archiveData.personal_graph_hidden_correction_count) || 0;
              accessStatus.textContent = `Снимок совпадает с версией. В нём показаны доступные исходники завершённых занятий этого ребёнка.${hiddenCorrections ? ` Скрыто исправлений без доступной цепочки исходников: ${hiddenCorrections}.` : ''}`;
            } catch (error) {
              if (currentView()) accessStatus.textContent = `Не удалось загрузить полный архив. ${errorText(error)}`;
            }
          }));
          accessPanel.append(previewButton, accessStatus, reviewedLabel, fullArchiveLabel, previewRoot);
          details.append(accessPanel);
        }
        const candidates = Array.isArray(version.context?.interest_candidates) ? version.context.interest_candidates : [];
        const interestChoices = [];
        if (candidates.length) {
          const operationLabels = { add: 'Добавить интерес', remove: 'Убрать интерес', avoid: 'Не предлагать этот сюжет', allow: 'Снова разрешить этот сюжет' };
          details.append(el('h4', '', 'Интересы из разговора'));
          details.append(el('p', 'review-note', canApprove ? 'В карточку попадут только отмеченные интересы. После подтверждения выбор сохраняется вместе с памятью.' : 'Предложения к этой версии памяти. Они добавляются в карточку только при отдельном выборе преподавателя.'));
          candidates.forEach(candidate => {
            if (!candidate.candidate_id || !candidate.interest || !Object.hasOwn(operationLabels, candidate.operation)) return;
            const row = el('article', 'memory-record');
            const label = `${operationLabels[candidate.operation]}: ${candidate.interest}`;
            if (canApprove) {
              const choice = el('input'); choice.type = 'checkbox'; choice.value = candidate.candidate_id;
              const check = el('label', 'check-line'); check.append(choice, el('span', '', label)); row.append(check); interestChoices.push(choice);
            } else row.append(el('p', '', `Предложение – ${operationLabels[candidate.operation].toLocaleLowerCase('ru')}: ${candidate.interest}`));
            if (candidate.quote) row.append(el('blockquote', '', candidate.quote));
            if (candidate.source_id) row.append(el('small', '', `Источник: ${candidate.source_id}`));
            details.append(row);
          });
        }
        if (canApprove) {
          const approve = el('button', 'button secondary', 'Подтвердить память для помощника'); approve.type = 'button';
          let acknowledged = null;
          details.append(el('p', 'review-note', 'Проверьте записи и исходные реплики. Подтверждённая память станет доступна помощнику ученика.'));
          if (previousSnapshot) {
            acknowledged = el('input'); acknowledged.type = 'checkbox';
            const acknowledgedLabel = el('label', 'check-line');
            acknowledgedLabel.append(acknowledged, el('span', '', 'Я понимаю, что новые сообщения не входят в эту версию и память нужно обновить отдельно.'));
            approve.disabled = true;
            acknowledged.addEventListener('change', () => { approve.disabled = !acknowledged.checked; });
            details.append(acknowledgedLabel);
          }
          approve.addEventListener('click', () => busy(approve, async () => {
            if (viewRevision !== state.viewRevision || topic !== $('#topic-select').value) return;
            if (previousSnapshot && !acknowledged?.checked) return;
            const interestCandidateIds = interestChoices.filter(choice => choice.checked).map(choice => choice.value);
            const allowFullArchive = Boolean(fullArchiveReviewedCheckbox?.checked && fullArchiveCheckbox?.checked);
            if (allowFullArchive && !fullArchiveFingerprint) return;
            [...interestChoices, ...accessReviewInputs, ...(acknowledged ? [acknowledged] : [])].forEach(choice => { choice.disabled = true; });
            try {
              const graphAccess = sourceMemory
                ? { reviewed_full_archive: allowFullArchive, allow_full_archive: allowFullArchive, ...(allowFullArchive ? { archive_snapshot_fingerprint: fullArchiveFingerprint } : {}) }
                : {};
              await request(`/learners/${encodeURIComponent(learnerId)}/memory/versions/${encodeURIComponent(version.version_id)}/confirm`, { method: 'POST', body: { expected_revision: data.revision, interest_candidate_ids: interestCandidateIds, ...graphAccess, ...(previousSnapshot ? { acknowledge_new_messages: true, expected_source_revision: data.source_revision } : {}) } });
              if (viewRevision !== state.viewRevision) return;
              const dashboard = await request(`/learners/${encodeURIComponent(learnerId)}/dashboard`);
              if (viewRevision !== state.viewRevision) return;
              state.dashboard = dashboard; state.revision = dashboard.revision ?? dashboard.profile?.revision ?? state.revision;
              renderDashboard(dashboard); renderNextStep();
              await loadMemory();
              if (viewRevision === state.viewRevision) toast('Память подтверждена');
            } catch (error) {
              if (viewRevision === state.viewRevision) {
                interestChoices.forEach(choice => { choice.disabled = false; });
                if (acknowledged) acknowledged.disabled = false;
                accessReviewInputs.forEach(choice => {
                  choice.disabled = !fullArchiveFingerprint || (choice === fullArchiveCheckbox && !fullArchiveReviewedCheckbox?.checked);
                });
                if (error.status === 409) {
                  await loadMemory();
                  toast('Память изменилась. Проверьте обновлённое предупреждение и исходные реплики.');
                  return;
                }
                throw error;
              }
            }
          })); details.append(approve);
        }
        root.append(details);
      });
      if (sources.length) root.append(sourceDetails(sources, 'Исходные реплики и заметки', { onCorrection: Number.isInteger(data.revision) && Number.isInteger(data.source_revision) ? (row, source) => {
        const open = el('button', 'button secondary', 'Исправить запись'); open.type = 'button';
        const form = el('form', 'work-form compact-form'); form.hidden = true;
        const input = el('textarea'); input.setAttribute('aria-label', 'Исправление записи'); input.maxLength = 2000; input.required = true; input.rows = 4;
        const save = el('button', 'button secondary', 'Сохранить исправление'); save.type = 'submit';
        const status = el('p', 'review-note'); status.setAttribute('role', 'status');
        form.append(el('p', 'review-note', 'Исходная запись сохранится. Это исправление сведений о прошлом занятии, а не новый результат или прогресс ребёнка.'), input, save, status);
        let pending = null, submitting = false;
        open.addEventListener('click', () => { form.hidden = !form.hidden; if (!form.hidden) input.focus(); });
        input.addEventListener('input', () => { if (pending && pending.text !== input.value) pending = null; });
        form.addEventListener('submit', async event => {
          event.preventDefault();
          if (submitting || !currentView() || !input.value.trim()) return;
          if (!pending || pending.text !== input.value) pending = { text: input.value, client_correction_id: crypto.randomUUID() };
          const correction = pending;
          submitting = true; save.disabled = true; input.disabled = true; open.disabled = true; status.textContent = 'Сохраняем исправление…';
          try {
            const result = await request(`/learners/${encodeURIComponent(learnerId)}/memory/sources/${encodeURIComponent(source.source_id)}/corrections`, { method: 'POST', body: { text: correction.text, expected_revision: data.revision, expected_source_revision: data.source_revision, client_correction_id: correction.client_correction_id } });
            if (sessionToken !== state.token || state.account?.role !== 'teacher') return;
            const job = { job_id: result.job_id, learnerId, topic: result.topic_id || source.topic_id || topic, sourceId: source.source_id, status: result.job_id ? 'not_checked' : 'missing_job' };
            state.memoryCorrectionJobs.set(result.job_id || correction.client_correction_id, job);
            if (!currentView()) return;
            const refreshed = await loadMemory();
            if (currentSelection() && refreshed?.generation === state.memoryViewRevision) $('#memory-status').textContent = `${correctionStatus(job.status)}${refreshed.rendered ? '' : ' Не удалось обновить список памяти. Нажмите «Обновить».'}`;
          } catch (error) {
            if (currentView()) status.textContent = `${errorText(error)} Черновик исправления сохранён в форме.${error.status ? '' : ' Исход запроса может быть неизвестен. Повтор без изменения текста использует тот же идентификатор.'}`;
          } finally {
            submitting = false; save.disabled = false; input.disabled = false; open.disabled = false;
          }
        });
        row.append(open, form);
      } : null }));
      return { rendered: true, generation: memoryViewRevision };
    } catch (error) { if (currentView()) $('#memory-status').textContent = errorText(error); return { rendered: false, generation: memoryViewRevision }; }
  }
  function appendSelectionWarnings(root, warnings) {
    if (!Array.isArray(warnings) || !warnings.length) return;
    const messages = {
      memory_budget_exceeded: 'Некоторые найденные фрагменты не вошли в память из-за ограничения объёма. Проверьте исходные реплики.',
      withheld_without_exact_source_chunk: 'Некоторые фрагменты связаны с найденным занятием, но их соответствие запросу не установлено. Они не включены в выбранную память.',
      retrieved_source_fragment_not_hydrated: 'Некоторые найденные исходные фрагменты не были подгружены для проверки. Сверьте историю занятия.',
      assistant_context_not_source_evidence: 'Реплики помощника без связанной исходной реплики не используются как самостоятельное свидетельство.',
      duplicate_source_turns: 'Некоторые найденные фрагменты пересекаются с уже выбранными. Сверьте исходные реплики.',
    };
    const codes = new Set(warnings.map(item => item?.code));
    codes.forEach(code => root.append(el('p', 'review-note', Object.hasOwn(messages, code) ? messages[code] : 'Часть найденных фрагментов не вошла в память. Проверьте исходные реплики.')));
  }
  async function loadMemoryDiagnostics() {
    const learnerId = state.learnerId, token = state.token, revision = state.viewRevision;
    if (!learnerId || state.account?.role !== 'teacher') return;
    const current = () => token === state.token && revision === state.viewRevision && learnerId === state.learnerId && state.account?.role === 'teacher';
    $('#memory-diagnostics-section').hidden = false;
    if (state.features.personal_memory === false) {
      $('#memory-diagnostics-index').replaceChildren();
      $('#memory-diagnostics-status').textContent = 'Память выключена – диагностика недоступна.';
      return;
    }
    $('#memory-diagnostics-status').textContent = 'Загружаем статус памяти и графового индекса…';
    try {
      const data = await request(`/learners/${encodeURIComponent(learnerId)}/memory/diagnostics/index`);
      if (!current()) return;
      renderDiagnosticsIndex(data);
      const budgetInput = $('#diagnostics-budget');
      if (!budgetInput.value && data.budgets?.selection_bytes) budgetInput.value = String(data.budgets.selection_bytes);
      $('#memory-diagnostics-status').textContent = 'Диагностика повторяет поиск подтверждённого чата: локальные эмбеддинги, исходники только из утверждённой памяти. Графовый индекс читается без изменений.';
    } catch (error) { if (current()) $('#memory-diagnostics-status').textContent = errorText(error); }
  }
  function renderDiagnosticsIndex(data) {
    const root = $('#memory-diagnostics-index'); root.replaceChildren();
    const index = data.index || {}, flags = data.flags || {}, snapshot = data.snapshot || {};
    const card = el('article', 'memory-summary-card');
    card.append(el('h3', '', 'Статус графового индекса'));
    const runLabel = index.run_id ? ` – запуск ${String(index.run_id).slice(0, 17)}` : '';
    card.append(el('p', 'memory-summary-meta', index.ready ? `Готов${runLabel}` : `Не готов – причина: ${index.reason || 'не указана'}`));
    card.append(el('p', 'review-note', `Файл пароля Neo4j: ${index.password_file_available ? 'доступен' : 'отсутствует'}. Подтверждённая память: ${data.approved_topic || 'нет'}. Источников: ${snapshot.source_count ?? 0}, занятий: ${snapshot.lesson_count ?? 0}.`));
    const table = el('table', 'diagnostics-table');
    [['Персональная память включена', flags.personal_memory_enabled ? 'да' : 'нет'],
     ['Режим поиска памяти', flags.retrieval_mode || '–'],
     ['Графовый канал поиска', flags.memory_graph_channel ? 'да' : 'нет'],
     ['Экспериментальный персональный граф', flags.experimental_personal_graph_enabled ? 'да' : 'нет'],
     ['Контекст модели, токены', flags.context_tokens ?? '–'],
     ['Модель ответов', flags.models?.chat || '–'],
     ['Модель эмбеддингов', flags.models?.embedding || '–'],
     ['Бюджет выбора, байты', data.budgets?.selection_bytes ?? '–'],
     ['Бюджет памяти, байты', data.budgets?.memory_bytes ?? '–'],
    ].forEach(([name, value]) => { const row = el('tr'); row.append(el('th', '', name), el('td', '', String(value))); table.append(row); });
    card.append(table);
    root.append(card);
  }
  function renderDiagnosticsQuoteCheck(check) {
    const card = el('article', 'memory-summary-card');
    card.append(el('h3', '', 'Проверка дословной цитаты'));
    if (check.status === 'not_requested') {
      card.append(el('p', 'review-note', 'Это не просьба о дословной цитате'));
      return card;
    }
    const outcomes = {
      unique: 'Одна реплика лучше всего совпала с запросом.',
      ambiguous: 'Несколько похожих реплик совпали с запросом одинаково хорошо.',
      unavailable: 'Нет подходящей реплики среди результатов пробного поиска.',
    };
    const author = check.author === 'assistant' ? 'помощник' : 'ученик';
    card.append(el('p', 'memory-summary-meta', `Автор цитаты – ${author}.`));
    card.append(el('p', 'review-note', outcomes[check.status]));
    const candidates = check.candidates || [];
    const selected = candidates.find(row => row.source_id === check.selected_source_id);
    const excerpt = row => `${row.source_id} · ${row.text}`;
    if (selected) {
      card.append(el('h4', '', 'Выбранная реплика'));
      card.append(el('blockquote', 'memory-text', excerpt(selected)));
    }
    card.append(el('h4', '', 'Кандидаты'));
    if (candidates.length) {
      const list = el('ul');
      candidates.forEach(row => list.append(el('li', '', excerpt(row))));
      card.append(list);
    } else {
      card.append(el('p', 'review-note', 'Среди найденных реплик нет кандидатов нужного автора.'));
    }
    return card;
  }
  function renderDiagnosticsRetrieval(data) {
    const root = $('#memory-diagnostics-results'); root.replaceChildren();
    if (data.quote_check) root.append(renderDiagnosticsQuoteCheck(data.quote_check));
    if (data.status === 'not_approved') {
      root.append(el('p', 'review-note', data.hint || 'Персональная память не подтверждена – поиск для ученика остаётся выключенным.'));
      return;
    }
    const context = data.context || {};
    const card = el('article', 'memory-summary-card');
    card.append(el('h3', '', 'Каналы поиска'));
    const channelNames = { chronological: 'Хронология', lexical: 'Слова', vector: 'Смысл', graph: 'Граф' };
    const channels = data.channels || {};
    const table = el('table', 'diagnostics-table');
    Object.keys(channels).forEach(name => {
      const ids = Array.isArray(channels[name]) ? channels[name] : [];
      const row = el('tr'); row.append(el('th', '', channelNames[name] || name), el('td', '', ids.length ? ids.join(', ') : '–')); table.append(row);
    });
    if (!Object.keys(channels).length) { const row = el('tr'); row.append(el('th', '', 'Каналы'), el('td', '', '–')); table.append(row); }
    card.append(table);
    card.append(el('p', 'memory-summary-meta', `Итоговый порядок: ${(data.ranked_source_ids || []).join(', ') || '–'} · Режим: ${data.retrieval_mode || '–'} · Бюджет: ${data.budget?.applied ?? '–'} байт`));
    const graph = data.graph_channel || {};
    if (graph.reason) card.append(el('p', 'review-note', `Графовый канал не использован – причина: ${graph.reason}.`));
    else if (Array.isArray(graph.source_ids) && graph.source_ids.length) card.append(el('p', 'review-note', `Графовый канал предложил источники: ${graph.source_ids.join(', ')}.`));
    appendSelectionWarnings(card, data.selection_warnings);
    card.append(el('h4', '', 'Выбранный контекст'));
    card.append(el('p', 'review-note', `Тема: ${data.topic_id || '–'}. Выбрано реплик: ${(context.sources || []).length}. Основания: ${(context.evidence_ids || []).join(', ') || '–'}.`));
    if (context.text) card.append(el('blockquote', 'memory-text', context.text)); else card.append(el('p', 'zone-empty', 'Ни одна исходная реплика не подошла к вопросу.'));
    root.append(card);
  }
  function renderNextStep() {
    const current = state.nextStepsByLearner.get(state.learnerId), root = $('#next-step-result'); root.replaceChildren(); root.hidden = !current?.result;
    $('#next-step-status').textContent = current?.statusText || '';
    $('#request-next-step').disabled = !!current?.submitting || (!!current?.job_id && !current.finished);
    $('#request-next-step').textContent = current?.job_id && !current.finished ? 'Проверить состояние' : 'Предложить следующий шаг';
    if (!current?.result) return;
    const data = current.result;
    const actionTitles = { enough_data_next_task: 'Предложить следующую задачу', independent_check: 'Провести самостоятельную проверку', continue_work: 'Продолжить работу', clarify_missing_observation: 'Уточнить недостающее наблюдение' };
    const actionTitle = Object.hasOwn(actionTitles, data.action) ? actionTitles[data.action] : data.action;
    root.append(el('h3', '', 'Предложенное действие'), el('p', 'review-note', topicTitle(topicById(data.topic_id) || { topic_id: data.topic_id })), el('p', 'next-step-action', actionTitle || 'Действие не указано.'), el('strong', '', 'Черновик обоснования'), el('p', '', data.reason || 'Обоснование не указано.'));
    if (Array.isArray(data.memory_warnings) && data.memory_warnings.length) {
      const warnings = el('section', 'review-note');
      warnings.append(el('strong', '', 'Часть кандидатов памяти не прошла проверку и не вошла в рекомендацию.'));
      const list = el('ul');
      data.memory_warnings.forEach(item => list.append(el('li', '', `Запись ${item.record_index} – ${item.code || 'ошибка контракта'}`)));
      warnings.append(list); root.append(warnings);
    }
    appendSelectionWarnings(root, data.memory_selection_warnings);
    if (Array.isArray(data.unknowns) && data.unknowns.length) { root.append(el('strong', '', 'Что нужно уточнить')); const list = el('ul'); data.unknowns.forEach(item => list.append(el('li', '', item))); root.append(list); }
    else root.append(el('p', 'review-note recommendation-empty-unknowns', 'В черновике неизвестные условия не перечислены. Это не подтверждает самостоятельность или освоение.'));
    const review = data.evidence_review;
    if (review?.version === 'recommendation-source-review-v1') {
      if (Array.isArray(review.attribution_checks) && review.attribution_checks.length) {
        const notes = el('section', 'review-note recommendation-attribution-check');
        notes.append(el('strong', '', 'Проверьте, кому приписан вопрос или подсказка.'));
        const list = el('ul');
        review.attribution_checks.forEach(item => list.append(el('li', '', item.quote)));
        notes.append(list, el('p', '', 'Сверьте эти слова с исходной заметкой и ролями участников диалога. Это предупреждение не определяет, есть ли ошибка.'));
        if (Array.isArray(review.attribution_contexts) && review.attribution_contexts.length) {
          notes.append(el('p', '', 'Другие выбранные диалоги могут относиться к другим событиям.'));
          notes.append(sourceDetails(review.attribution_contexts, 'Другие выбранные диалоги и исправления', {
            showDialogueContext: true, suppressId: true,
            uncitedLabel: 'В ссылках черновика не указана.'
          }));
        }
        root.append(notes);
      }
      if (Array.isArray(review.source_unknowns) && review.source_unknowns.length) {
        const notes = el('section', 'recommendation-source-unknowns'); notes.append(el('strong', '', 'Неопределённость, отмеченная в источниках'));
        review.source_unknowns.forEach(item => {
          const row = el('article', 'memory-record');
          row.append(el('small', '', `${item.condition === 'support' ? 'Условия помощи' : 'Самостоятельность'} · ${item.source_id}`), el('blockquote', '', item.quote));
          if (item.cited === false) row.append(el('small', '', 'Источник не указан в ссылках черновика.'));
          notes.append(row);
        }); root.append(notes);
      }
      if (Array.isArray(review.sources) && review.sources.length) {
        const evidence = sourceDetails(review.sources, 'Реплики для проверки обоснования', { showDialogueContext: true }); evidence.classList.add('recommendation-evidence'); root.append(evidence);
      }
      root.append(el('p', 'review-note', 'Сверьте обоснование с репликами, особенно автора вопроса и помощь. Заметка и диалог могут описывать одно событие. Допустимая ссылка сама по себе не подтверждает верность вывода.'));
    }
    if (data.review_required) root.append(el('p', 'review-note', 'Требуется просмотр преподавателем.'));
    if (data.stale) root.append(el('p', 'review-note', 'Использована последняя готовая память. Есть ещё не обработанные занятия.'));
    if (Array.isArray(data.sources) && data.sources.length) root.append(sourceDetails(data.sources));
    const use = el('button', 'button secondary wide', 'Создать задание по рекомендации'); use.type = 'button';
    use.disabled = !data.next_step_id || (data.revision != null && data.revision !== state.revision);
    if (use.disabled && data.next_step_id) root.append(el('p', 'review-note', 'Профиль изменился. Подготовьте рекомендацию заново.'));
    use.addEventListener('click', () => {
      if (state.nextStepsByLearner.get(state.learnerId)?.result !== data) return;
      const select = $('#topic-select');
      if (![...select.options].some(option => option.value === data.topic_id)) select.add(new Option(data.topic_id, data.topic_id));
      select.value = data.topic_id; current.useForTask = true;
      $('#task-form').requestSubmit();
    }); root.append(use);
  }
  async function pollNextStep(learnerId, jobId, viewRevision) {
    const current = state.nextStepsByLearner.get(learnerId);
    if (!current || current.pollingRevision === viewRevision) return;
    current.pollingRevision = viewRevision;
    try {
      for (let attempt = 0; attempt < 150; attempt++) {
        if (viewRevision !== state.viewRevision || !state.token) return;
        const job = await request(`/memory/jobs/${encodeURIComponent(jobId)}`);
        if (viewRevision !== state.viewRevision) return;
        if (['succeeded', 'completed'].includes(job.status)) { current.result = job.result; current.finished = true; current.statusText = 'Рекомендация готова к просмотру.'; renderNextStep(); loadMemory(); return; }
        if (['failed', 'unknown_outcome', 'outcome_unknown', 'cancelled', 'unknown'].includes(job.status)) { current.finished = true; current.statusText = `Рекомендация не подготовлена. ${typeof job.error === 'string' ? job.error : job.error?.message || 'Проверьте состояние сервиса.'}`; renderNextStep(); return; }
        current.statusText = job.status === 'running' ? 'Готовим рекомендацию…' : 'Ожидаем свободного места для генерации…'; renderNextStep();
        await new Promise(resolve => setTimeout(resolve, 2000));
      }
      current.statusText = 'Задание продолжает выполняться. Нажмите «Проверить состояние».'; renderNextStep();
    } catch (error) { if (viewRevision === state.viewRevision) { current.statusText = `${errorText(error)} Задание сохранено. Проверьте состояние позже.`; renderNextStep(); } }
    finally {
      if (current.pollingRevision === viewRevision) delete current.pollingRevision;
      if (viewRevision === state.viewRevision && !current.finished) { $('#request-next-step').disabled = false; $('#request-next-step').textContent = 'Проверить состояние'; }
    }
  }
  function appendProposalMemory(root, data) {
    let count = 0;
    const groups = Array.isArray(data.memory_records) ? [{ memory_records: data.memory_records }] : [...(data.cards || []), ...(data.updates || [])];
    if (!groups.some(group => group.memory_records?.length || group.proposed_memory_records?.length)) Object.entries(data.metadata?.memory_sources || {}).forEach(([learner_id, source]) => groups.push({ learner_id, memory_records: [{ ...source, support_level: 'unknown' }] }));
    groups.forEach(group => {
      const records = group.memory_records || group.proposed_memory_records || [];
      if (!Array.isArray(records) || !records.length) return;
      if (!count) root.append(el('h4', '', 'Записи памяти для подтверждения'));
      appendMemoryRecords(root, records); count += records.length;
    });
    if (count) root.append(el('p', 'review-note', 'Подтверждение сохраняет эти записи вместе с изменениями профиля. Выводы модели о навыках требуют отдельной проверки.'));
    return count;
  }
  function addProposalSummary(data) {
    const box = $('#proposal-result'); box.replaceChildren(); box.hidden = false;
    box.append(el('h3', '', 'Предложение к профилю'));
    const updates = data.updates || [];
    const memoryCount = appendProposalMemory(box, data);
    if (!updates.length && !memoryCount) { box.append(el('p', '', 'Из заметки не удалось определить изменение профиля. Уточните тему и наблюдаемый результат.')); return; }
    updates.forEach(update => {
      const change = el('div', 'proposal-change'); change.append(el('p', '', update.summary || update.changes?.join(', ') || 'Профиль будет обновлён после проверки.'));
      (update.warnings || []).forEach(warning => change.append(el('p', '', `Для проверки: ${warning}`)));
      box.append(change);
    });
    if (data.proposal_id) {
      state.proposal = data.proposal_id;
      const controls = el('div', 'proposal-actions'), review = el('button', 'button secondary', 'Посмотреть профиль'), confirm = el('button', 'button primary', 'Подтвердить'); review.type = confirm.type = 'button';
      review.addEventListener('click', () => busy(review, async () => { const proposal = await request(`/lessons/proposals/${encodeURIComponent(state.proposal)}`); renderProposal(proposal); }));
      confirm.addEventListener('click', () => busy(confirm, async () => { await request(`/lessons/proposals/${encodeURIComponent(state.proposal)}/confirm`, { method: 'POST' }); toast('Изменение подтверждено'); $('#proposal-result').hidden = true; await selectLearner(state.learnerId); }));
      controls.append(review, confirm); box.append(controls);
    }
  }
  function renderProposal(data) {
    const box = $('#proposal-result'); box.replaceChildren(); box.hidden = false; box.append(el('h3', '', 'Проверьте профиль перед подтверждением'));
    let foundChanges = false;
    (data.cards || []).forEach(row => {
      const profile = row.proposed_card || {}, before = state.dashboard?.profile || {}, goal = profile.rag_context?.current_goal;
      const oldGoal = before.rag_context?.current_goal?.goal || 'не указана', nextGoal = goal?.goal || 'не указана';
      box.append(el('p', '', `Профиль ${row.learner_id || state.learnerId} · версия ${row.base_revision ?? '–'}`));
      const compare = (label, oldValue, nextValue) => {
        const pretty = value => Array.isArray(value) ? value.map(id => topicTitle(topicById(id) || { topic_id: id })).join(', ') || 'нет' : String(value || 'нет');
        if (JSON.stringify(oldValue || []) === JSON.stringify(nextValue || [])) return;
        foundChanges = true;
        const change = el('p', 'proposal-change'); change.append(el('strong', '', `${label}: `), document.createTextNode(`${pretty(oldValue)} → ${pretty(nextValue)}`)); box.append(change);
      };
      compare('Цель', oldGoal, nextGoal);
      compare('Темы профиля', before.rag_context?.current_topics || [], profile.rag_context?.current_topics || []);
      compare('Интересы', before.interests || [], profile.interests || []);
      compare('Класс', before.grade || '', profile.grade || '');
    });
    const memoryCount = appendProposalMemory(box, data);
    if (!foundChanges && !memoryCount) box.append(el('p', '', 'В предложенном профиле нет отличий в цели, темах, интересах и классе. Проверьте заметку перед подтверждением.'));
    box.append(el('p', '', 'После подтверждения показанные изменения попадут в учебный профиль.'));
    const confirm = el('button', 'button primary wide', 'Подтвердить изменение профиля'); confirm.type = 'button'; confirm.addEventListener('click', () => busy(confirm, async () => { await request(`/lessons/proposals/${encodeURIComponent(data.proposal_id || state.proposal)}/confirm`, { method: 'POST' }); toast('Изменение подтверждено'); box.hidden = true; await selectLearner(state.learnerId); })); box.append(confirm);
  }
  function chatBubble(role, text, tool) {
    const bubble = el('div', `chat-bubble ${role}`, role === 'assistant' ? undefined : text);
    if (role === 'assistant' && tool?.operation === 'print_output' && tool.status === 'verified' && typeof tool.facts?.stdout === 'string') {
      const stdout = tool.facts.stdout;
      bubble.replaceChildren(el('p', '', 'Проверенный вывод:'), el('pre', 'learning-tool-stdout', stdout));
      bubble.append(el('p', 'field-hint', !stdout ? 'Вывод пустой.' : stdout.endsWith('\n') ? 'В конце есть перевод строки.' : 'В конце нет перевода строки.'));
    } else if (role === 'assistant') bubble.append(renderAssistantReply(text));
    return bubble;
  }
  function updateChat(role, text, citations = [], tool = null) {
    const bubble = chatBubble(role, text, tool);
    if (role === 'assistant' && citations.length) {
      const tags = el('div', 'chat-citations'); tags.append(document.createTextNode('Материалы: '));
      citations.slice(0, 5).forEach(item => tags.append(el('span', '', citationLabel(item))));
      bubble.append(tags);
    }
    $('#chat-log').append(bubble);
    if (state.learnerId) { const history = state.chatByLearner.get(state.learnerId) || []; history.push({ role, content: text, tool }); state.chatByLearner.set(state.learnerId, history.slice(-40)); }
    bubble.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }
  function citationLabel(item) {
    const context = `${item?.subject_id || ''} ${item?.topic_id || ''} ${item?.source_file || ''}`.toLocaleLowerCase('ru');
    if (/python|_py|py_/.test(context)) return 'Материал по Python';
    if (/scratch/.test(context)) return 'Материал по Scratch';
    if (/math|математ/.test(context)) return 'Учебный материал по математике';
    if (/programming|программ/.test(context)) return 'Учебный материал по программированию';
    return 'Учебный материал';
  }
  function renderChatHistory(learnerId) {
    const root = $('#chat-log'); root.replaceChildren(el('div', 'chat-bubble assistant', greeting));
    (state.chatByLearner.get(learnerId) || []).forEach(message => {
      const bubble = chatBubble(message.role, message.content, message.tool);
      const status = message.role === 'user' && ({ pending:'Ответ ещё готовится.', unknown_outcome:'Результат запроса неизвестен.', failed:'Сообщение не получило ответа.' })[message.delivery_status];
      if (status) bubble.append(el('small', 'field-hint', status));
      root.append(bubble);
    });
  }
  function recoveryBlocksMessages() {
    if (state.account?.role !== 'student') return false;
    const recovery = sessionRecovery.get(state.learnerId);
    return !state.learnerId || sessionClosures.has(state.learnerId) || !recovery || recovery.loading || !!recovery.error ||
      state.learningSessionsByLearner.get(state.learnerId)?.status === 'active' && !!recovery.unresolved_status;
  }
  function validCurrentSession(data) {
    if (data?.available === false) return true;
    return data?.available === true && typeof data.learning_session_id === 'string' && !!data.learning_session_id &&
      typeof data.topic_id === 'string' && !!data.topic_id && typeof data.topic_title === 'string' &&
      (data.session_mode === undefined || ['standard', 'autonomous_division'].includes(data.session_mode)) &&
      ['math', 'python', 'scratch', 'programming', 'general'].includes(data.subject_id) && data.status === 'active' &&
      typeof data.history_truncated === 'boolean' && [null, 'pending', 'unknown_outcome'].includes(data.unresolved_status) &&
      Array.isArray(data.messages) && data.messages.length <= 40 && data.messages.every(message =>
        ['user', 'assistant'].includes(message?.role) && typeof message.content === 'string' &&
        (message.delivery_status === undefined || ['completed', 'failed', 'pending', 'unknown_outcome'].includes(message.delivery_status)));
  }
  async function restoreLearningSession() {
    if (state.account?.role !== 'student' || !state.learnerId || sessionClosures.has(state.learnerId) || state.pendingMessages.has(state.learnerId)) return;
    const learnerId = state.learnerId, token = state.token, viewRevision = state.viewRevision;
    const recovery = { loading:true };
    sessionRecovery.set(learnerId, recovery); guidedViewRevision++; chatReturnAttempt = null;
    renderLearningSession();
    const currentView = () => token === state.token && learnerId === state.learnerId && viewRevision === state.viewRevision &&
      state.account?.role === 'student' && sessionRecovery.get(learnerId) === recovery && !state.pendingMessages.has(learnerId);
    try {
      const data = await request(`/learners/${encodeURIComponent(learnerId)}/learning-sessions/current`);
      if (!currentView()) return;
      if (!validCurrentSession(data)) throw new Error('Сервер не смог восстановить занятие. Обнови его состояние.');
      if (data.available) {
        state.learningSessionsByLearner.set(learnerId, { learning_session_id:data.learning_session_id,
          topic_id:data.topic_id, topic_title:data.topic_title, subject_id:data.subject_id, status:'active',
          session_mode:data.session_mode || 'standard' });
        if (data.session_mode === 'autonomous_division') {
          state.chatTopicsByLearnerSubject.set(`${learnerId}:math`, guidedTopic);
          $('#chat-subject').value = 'math'; $('#chat-topic').value = guidedTopic; $('#chat-mode').value = 'autonomous_division';
          if (data.unresolved_status) autonomousContexts.set(`${learnerId}:${guidedTopic}`, {
            available: false, reason: data.unresolved_status
          });
        }
        state.chatByLearner.set(learnerId, data.messages.map(message => ({ role:message.role, content:message.content, delivery_status:message.delivery_status })));
        sessionRecovery.set(learnerId, { loading:false, unresolved_status:data.unresolved_status, history_truncated:data.history_truncated });
      } else {
        const previous = state.learningSessionsByLearner.get(learnerId);
        if (previous?.status === 'active') state.learningSessionsByLearner.set(learnerId, { ...previous, status:'completed', ended_elsewhere:true });
        sessionRecovery.set(learnerId, { loading:false, unresolved_status:null, history_truncated:false });
      }
      renderChatHistory(learnerId); renderLearningSession();
      if (state.dashboard) {
        if ($('#chat-mode').value === 'autonomous_division') refreshAutonomous();
        else refreshGuided();
      }
      refreshGuidedLessonState();
    } catch (error) {
      if (!currentView()) return;
      sessionRecovery.set(learnerId, { loading:false, error:errorText(error) });
      renderLearningSession();
    }
  }
  function resetLearningArchive() {
    learningArchive = null; $('#learning-archive').open = false;
    $('#learning-archive-list').replaceChildren(); $('#learning-archive-log').replaceChildren();
    $('#learning-archive-status').textContent = ''; $('#learning-archive-detail-status').textContent = '';
    $('#learning-archive-view').hidden = true; $('#more-learning-sessions').hidden = true;
    $('#older-learning-messages').hidden = true; $('#refresh-learning-archive').disabled = false;
  }
  function archiveIsCurrent(view) {
    return view === learningArchive && view.token === state.token && view.learnerId === state.learnerId &&
      view.viewRevision === state.viewRevision && state.account?.role === 'student';
  }
  function archiveDate(value) {
    return formatDisplayDate(value, { year:'numeric', hour:'2-digit', minute:'2-digit' });
  }
  function validArchiveCursor(cursor) { return cursor === null || typeof cursor === 'string' && cursor.length > 0 && cursor.length <= 1024; }
  function validSavedMessages(messages) {
    return Array.isArray(messages) && messages.length <= 40 && messages.every(message =>
      ['user', 'assistant'].includes(message?.role) && typeof message.content === 'string' &&
      (message.delivery_status === undefined || ['completed', 'failed', 'pending', 'unknown_outcome'].includes(message.delivery_status)));
  }
  function renderLearningArchive() {
    const view = learningArchive;
    if (!view || !archiveIsCurrent(view)) return;
    $('#refresh-learning-archive').disabled = view.listLoading;
    $('#learning-archive-status').textContent = view.listError || (view.listLoading ? 'Загружаем прошлые занятия…' : view.loaded && !view.sessions.length ? 'Завершённых занятий пока нет.' : '');
    const list = $('#learning-archive-list'); list.replaceChildren();
    view.sessions.forEach(session => {
      const button = el('button', 'learning-archive-item'); button.type = 'button';
      button.setAttribute('aria-pressed', String(view.selection?.id === session.learning_session_id));
      button.append(el('span', '', session.topic_title), el('small', '', archiveDate(session.completed_at)));
      button.addEventListener('click', () => openArchivedSession(session)); list.append(button);
    });
    $('#more-learning-sessions').hidden = !view.next_cursor; $('#more-learning-sessions').disabled = view.listLoading;
    const selected = view.selection; $('#learning-archive-view').hidden = !selected;
    if (!selected) { $('#learning-archive-log').replaceChildren(); return; }
    $('#learning-archive-title').textContent = selected.title;
    $('#learning-archive-detail-status').textContent = selected.error || (selected.loading ? 'Загружаем переписку…' : selected.olderLoading ? 'Загружаем ранние сообщения…' : selected.messages.length ? 'Завершённое занятие. Это просмотр прошлой переписки.' : 'В этом занятии нет доступных сообщений.');
    $('#older-learning-messages').hidden = !selected.next_cursor; $('#older-learning-messages').disabled = selected.loading || selected.olderLoading;
    const log = $('#learning-archive-log'); log.replaceChildren();
    selected.messages.forEach(message => {
      const bubble = chatBubble(message.role, message.content);
      if (message.created_at) {
        const time = el('time', 'conversation-message-time', formatDisplayDate(message.created_at, { year:'numeric', hour:'2-digit', minute:'2-digit', second:'2-digit' }));
        time.dateTime = message.created_at; time.title = `${message.created_at} · ${displayTimezone()}`; bubble.append(time);
      }
      if (message.source_id) bubble.append(el('small', 'field-hint', `Источник: ${message.source_id}`));
      const status = message.role === 'user' && ({ pending:'Ответ не был завершён.', unknown_outcome:'Результат запроса остался неизвестным.', failed:'Сообщение не получило ответа.' })[message.delivery_status];
      if (status) bubble.append(el('small', 'field-hint', status));
      log.append(bubble);
    });
  }
  async function loadLearningArchive(more = false) {
    if (state.account?.role !== 'student' || !state.learnerId) return;
    if (!learningArchive) learningArchive = { learnerId:state.learnerId, token:state.token, viewRevision:state.viewRevision,
      sessions:[], loaded:false, next_cursor:null, listLoading:false, selection:null };
    const view = learningArchive;
    if (!archiveIsCurrent(view) || view.listLoading || more && !view.next_cursor) return;
    const before = more ? view.next_cursor : null;
    view.listLoading = true; view.listError = null; renderLearningArchive();
    try {
      const query = before ? `?${new URLSearchParams({ before })}` : '';
      const data = await request(`/learners/${encodeURIComponent(view.learnerId)}/learning-sessions${query}`);
      if (!archiveIsCurrent(view)) return;
      const valid = Array.isArray(data.sessions) && data.sessions.length <= 10 && validArchiveCursor(data.next_cursor) &&
        data.sessions.every(session => typeof session?.learning_session_id === 'string' && !!session.learning_session_id &&
          typeof session.topic_id === 'string' && typeof session.topic_title === 'string' && typeof session.subject_id === 'string' && typeof session.completed_at === 'string');
      if (!valid || before && data.next_cursor === before) throw new Error('Список занятий не удалось прочитать. Обнови список.');
      const sessions = more ? [...view.sessions, ...data.sessions] : data.sessions;
      if (new Set(sessions.map(session => session.learning_session_id)).size !== sessions.length) throw new Error('Список занятий изменился. Обнови список.');
      view.sessions = sessions; view.next_cursor = data.next_cursor; view.loaded = true;
    } catch (error) { if (archiveIsCurrent(view)) view.listError = 'Не удалось загрузить прошлые занятия. Нажми «Обновить список», чтобы попробовать ещё раз.'; }
    finally { if (archiveIsCurrent(view)) { view.listLoading = false; renderLearningArchive(); } }
  }
  function openArchivedSession(session) {
    const view = learningArchive;
    if (!view || !archiveIsCurrent(view)) return;
    view.selection = { id:session.learning_session_id, title:session.topic_title, messages:[], next_cursor:null, loading:false };
    loadArchivedMessages();
  }
  async function loadArchivedMessages(older = false) {
    const view = learningArchive, selected = view?.selection;
    if (!view || !archiveIsCurrent(view) || !selected || selected.loading || selected.olderLoading || older && !selected.next_cursor) return;
    const before = older ? selected.next_cursor : null;
    selected[older ? 'olderLoading' : 'loading'] = true; selected.error = null; renderLearningArchive();
    const current = () => archiveIsCurrent(view) && view.selection === selected;
    try {
      const query = before ? `?${new URLSearchParams({ before })}` : '';
      const data = await request(`/learners/${encodeURIComponent(view.learnerId)}/learning-sessions/${encodeURIComponent(selected.id)}/history${query}`);
      if (!current()) return;
      if (data.learning_session_id !== selected.id || data.status !== 'completed' || typeof data.topic_title !== 'string' ||
          !validSavedMessages(data.messages) || !validArchiveCursor(data.next_cursor) || before && data.next_cursor === before) throw new Error('Переписку не удалось прочитать. Открой занятие ещё раз.');
      selected.title = data.topic_title; selected.messages = older ? [...data.messages, ...selected.messages] : data.messages;
      selected.next_cursor = data.next_cursor;
    } catch (error) {
      if (current()) {
        selected.error = [403, 404, 409].includes(error.status) ? 'Эта переписка сейчас недоступна. Обнови список занятий.' : 'Не удалось загрузить переписку. Открой занятие ещё раз.';
        if ([403, 404, 409].includes(error.status)) { selected.messages = []; selected.next_cursor = null; }
      }
    } finally {
      if (current()) { selected.loading = false; selected.olderLoading = false; renderLearningArchive(); }
    }
  }
  const actionLabels = { division_check: 'Проверить деление', division_places: 'Разряды частного', division_practice: 'Дать пример', print_output: 'Вывод Python', division_guided: 'Решать по шагам', autonomous_division: 'Самостоятельно делить' };
  function guidedKey() { return `${state.learnerId}:${$('#chat-topic').value}`; }
  function canonicalGuidedKey() { return `${state.learnerId}:${guidedTopic}`; }
  function canReturnFromChat() {
    if (state.account?.role !== 'student' || !state.learnerId || recoveryBlocksMessages() || $('#chat-mode').value !== 'chat' || $('#chat-subject').value !== 'math' || state.pendingMessages.has(state.learnerId)) return false;
    const session = state.learningSessionsByLearner.get(state.learnerId);
    if (session?.status === 'active' && session.topic_id !== guidedTopic) return false;
    const chosen = state.chatTopicsByLearnerSubject.get(`${state.learnerId}:math`);
    return !chosen || chosen === guidedTopic;
  }
  function usableGuidedBookmark(entry) {
    const cursor = entry?.guided_division;
    return entry?.available === true && !entry.loading && !entry.error &&
      ['current_session', 'approved_memory'].includes(entry.origin) &&
      typeof entry.source_learning_session_id === 'string' && entry.source_learning_session_id.length > 0 &&
      typeof cursor?.state_id === 'string' && cursor.state_id.length > 0 &&
      ['active', 'paused'].includes(cursor.status) &&
      Number.isSafeInteger(cursor.dividend) && cursor.dividend > 0 && cursor.dividend <= 999999 &&
      Number.isSafeInteger(cursor.divisor) && cursor.divisor > 0 && cursor.divisor <= 99;
  }
  function bookmarkIdentity(entry) {
    const cursor = entry?.guided_division || {};
    return JSON.stringify([entry?.origin, entry?.source_learning_session_id, entry?.active_learning_session_id || null,
      ...['version', 'state_id', 'dividend', 'divisor', 'step_index', 'phase', 'status'].map(key => cursor[key])]);
  }
  function renderChatReturn(pending) {
    const entry = guidedContexts.get(canonicalGuidedKey());
    const shown = canReturnFromChat() && usableGuidedBookmark(entry);
    $('#chat-guided-return').hidden = !shown;
    $('#chat-guided-return-label').textContent = shown ? `${topicTitle(topicById(guidedTopic) || { title: guidedTopicTitle })} · ${entry.guided_division.dividend} : ${entry.guided_division.divisor}` : '';
    $('#chat-guided-return-message').textContent = !shown ? '' : entry.origin === 'approved_memory'
      ? 'Записи прошлого занятия просмотрены учителем. Можно вернуться к сохранённому примеру.'
      : 'Последний проверенный шаг сохранён. Можно вернуться к нему, когда захочешь.';
    $('#chat-guided-return-button').disabled = !shown || !!pending || !!chatReturnAttempt;
  }
  function renderGuided(pending) {
    const shown = $('#chat-mode').value === 'division_guided';
    $('#guided-division-panel').hidden = !shown;
    if (!shown) return;
    const entry = guidedContexts.get(guidedKey()), cursor = entry?.guided_division;
    const ready = entry?.available && cursor && !entry.loading;
    const answering = ready && !entry.resume_required && entry.origin === 'current_session' && cursor.status === 'active';
    const resuming = ready && (entry.resume_required || entry.origin === 'approved_memory' || cursor.status === 'paused');
    const unavailableMessage = {
      teacher_review_required: 'Для продолжения учителю нужно проверить записи прошлого занятия. Пока можно начать новый пример.',
      corrected_guided_source: 'Запись сохранённого шага исправлена. Продолжение этого примера недоступно. Можно начать новый.',
      later_message_barrier: 'После этого шага выбрано другое учебное действие. Можно начать новый пример.',
      message_outcome_unavailable: 'Результат предыдущего сообщения пока не подтверждён. Продолжение недоступно.',
      invalid_guided_chain: 'Сохранённый шаг не удалось проверить. Можно начать новый пример.',
      another_actor: 'Сохранённого шага для этого входа нет. Можно начать новый пример.',
      exercise_completed: 'Этот пример завершён. Можно начать новый.'
    }[entry?.reason];
    $('#guided-division-status').textContent = entry?.loading ? 'Проверяем сохранённый шаг…' : entry?.error ||
      (ready ? entry.resume_required ? 'Последний проверенный шаг сохранён. После беседы можно вернуться к нему.' : entry.origin === 'approved_memory' ? 'Есть просмотренный учителем пример. Продолжи его явно или начни новый.' : cursor.status === 'paused' ? 'Пример на паузе.' : 'Один вопрос – один шаг. Готовый ответ не показываем.' : unavailableMessage || (cursor?.status === 'completed' ? 'Этот пример завершён. Можно начать новый.' : 'Сохранённого шага для продолжения нет. Можно начать новый пример.'));
    $('#guided-division-example').hidden = !cursor;
    $('#guided-division-example').textContent = cursor ? `${cursor.dividend} : ${cursor.divisor}` : '';
    $('#guided-division-prompt').hidden = !entry?.prompt;
    $('#guided-division-prompt').textContent = entry?.prompt || '';
    $('#guided-division-answer-form').hidden = !answering;
    $('#guided-division-hint').hidden = !answering;
    $('#guided-division-pause').hidden = !answering;
    $('#guided-division-resume').hidden = !resuming;
    $('#guided-division-resume').textContent = entry?.resume_required ? 'Вернуться к сохранённому шагу' : 'Продолжить пример';
    $('#guided-division-refresh').hidden = false;
    $$('#guided-division-panel input, #guided-division-panel button').forEach(field => { field.disabled = !!pending || !!entry?.loading || recoveryBlocksMessages(); });
  }
  async function refreshGuided() {
    const mode = $('#chat-mode').value, inGuided = mode === 'division_guided';
    if (state.account?.role !== 'student' || !state.learnerId || recoveryBlocksMessages() || !inGuided && !canReturnFromChat()) return null;
    const learnerId = state.learnerId, key = canonicalGuidedKey(), token = state.token, revision = ++guidedViewRevision;
    if (inGuided && $('#chat-topic').value !== guidedTopic) { renderLearningSession(); return null; }
    const query = new URLSearchParams({ topic_id: guidedTopic });
    const session = state.learningSessionsByLearner.get(learnerId);
    const sessionIdentity = () => {
      const current = state.learningSessionsByLearner.get(learnerId);
      return JSON.stringify([current?.learning_session_id, current?.status, current?.topic_id]);
    };
    const priorSession = sessionIdentity(), viewRevision = state.viewRevision, subject = $('#chat-subject').value, topic = $('#chat-topic').value;
    const currentView = () => revision === guidedViewRevision && token === state.token && learnerId === state.learnerId &&
      viewRevision === state.viewRevision && mode === $('#chat-mode').value && subject === $('#chat-subject').value &&
      topic === $('#chat-topic').value && priorSession === sessionIdentity() && !state.pendingMessages.has(learnerId);
    if (session?.status === 'active') query.set('learning_session_id', session.learning_session_id);
    guidedContexts.set(key, { loading: true }); renderLearningSession();
    try {
      const data = await request(`/learners/${encodeURIComponent(learnerId)}/guided-division?${query}`);
      if (!currentView()) return null;
      guidedContexts.set(key, data);
      if (inGuided && data.active_learning_session_id) state.learningSessionsByLearner.set(learnerId, { learning_session_id: data.active_learning_session_id, topic_id: guidedTopic, topic_title: guidedTopicTitle, subject_id: 'math', status: 'active' });
      renderLearningSession();
      return data;
    } catch (error) {
      if (!currentView()) return null;
      guidedContexts.set(key, { error: errorText(error) });
      renderLearningSession();
      return null;
    }
  }
  function autonomousKey() { return `${state.learnerId}:${guidedTopic}`; }
  function autonomousAvailable() { return state.features.autonomous_division === true && state.account?.role === 'student'; }
  function autonomousAccessDenied(error) {
    return error.status === 404 && ['autonomous division is not enabled', 'autonomous division is not enabled for this account'].includes(error.detail);
  }
  const autonomousUnavailableMessage = 'Самостоятельная практика сейчас недоступна для этой учётной записи. Переписка сохранена. Можно завершить занятие и открыть его в истории.';
  function renderAutonomous(pending) {
    const shown = $('#chat-mode').value === 'autonomous_division';
    $('#autonomous-division-panel').hidden = !shown;
    if (!shown) return;
    const entry = autonomousContexts.get(autonomousKey());
    const cursor = entry?.state;
    const ready = entry?.available === true && cursor && !entry.loading && !entry.error;
    const resumed = ready && !entry.resume_required && cursor.status === 'active';
    const canStart = !entry?.loading && !entry?.error && (!entry || entry.reason === 'no_saved_autonomous_step');
    $('#autonomous-division-example').hidden = !cursor;
    let displayStatus;
    if (!autonomousAvailable()) displayStatus = autonomousUnavailableMessage;
    else if (entry?.loading) displayStatus = '\u0412\u043e\u0441\u0441\u0442\u0430\u043d\u0430\u0432\u043b\u0438\u0432\u0430\u0435\u043c \u043f\u0440\u0438\u043c\u0435\u0440\u2026';
    else if (entry?.error) displayStatus = entry.error;
    else if (entry?.reason === 'no_saved_autonomous_step') displayStatus = '\u0421\u043e\u0445\u0440\u0430\u043d\u0451\u043d\u043d\u043e\u0433\u043e \u043f\u0440\u0438\u043c\u0435\u0440\u0430 \u043d\u0435\u0442. \u041c\u043e\u0436\u043d\u043e \u043d\u0430\u0447\u0430\u0442\u044c \u043d\u043e\u0432\u044b\u0439. \u041e\u0442\u0432\u0435\u0442\u044b \u0437\u0434\u0435\u0441\u044c \u043d\u0435 \u043f\u043e\u0434\u0442\u0432\u0435\u0440\u0436\u0434\u0430\u044e\u0442 \u043e\u0441\u0432\u043e\u0435\u043d\u0438\u0435 \u0442\u0435\u043c\u044b.';
    else if (!ready) displayStatus = entry?.reason === 'unknown_outcome' ? '\u0420\u0435\u0437\u0443\u043b\u044c\u0442\u0430\u0442 \u043f\u0440\u043e\u0448\u043b\u043e\u0433\u043e \u0434\u0435\u0439\u0441\u0442\u0432\u0438\u044f \u043d\u0435\u0438\u0437\u0432\u0435\u0441\u0442\u0435\u043d. \u041e\u0431\u043d\u043e\u0432\u0438 \u0441\u043e\u0441\u0442\u043e\u044f\u043d\u0438\u0435 \u2013 \u043f\u0440\u0435\u0436\u043d\u0438\u0439 \u0448\u0430\u0433 \u043d\u0435 \u043f\u043e\u0434\u0441\u0442\u0430\u0432\u043b\u044f\u0435\u0442\u0441\u044f.' : '\u0421\u043e\u0445\u0440\u0430\u043d\u0451\u043d\u043d\u044b\u0435 \u0434\u0435\u0439\u0441\u0442\u0432\u0438\u044f \u043d\u0435 \u0443\u0434\u0430\u043b\u043e\u0441\u044c \u043f\u0440\u043e\u0432\u0435\u0440\u0438\u0442\u044c. \u041f\u0440\u043e\u0434\u043e\u043b\u0436\u0435\u043d\u0438\u0435 \u043d\u0435\u0434\u043e\u0441\u0442\u0443\u043f\u043d\u043e.';
    else if (entry.resume_required) displayStatus = '\u041f\u0440\u0438\u043c\u0435\u0440 \u0441\u043e\u0445\u0440\u0430\u043d\u0451\u043d \u0432 \u043f\u0440\u043e\u0448\u043b\u043e\u043c \u0437\u0430\u043d\u044f\u0442\u0438\u0438. \u0415\u0433\u043e \u043c\u043e\u0436\u043d\u043e \u043f\u0440\u043e\u0434\u043e\u043b\u0436\u0438\u0442\u044c \u0438\u043b\u0438 \u044f\u0432\u043d\u043e \u043f\u0440\u0435\u0440\u0432\u0430\u0442\u044c.';
    else if (cursor.status === 'paused') displayStatus = '\u041f\u0440\u0438\u043c\u0435\u0440 \u043d\u0430 \u043f\u0430\u0443\u0437\u0435. \u041c\u0435\u0441\u0442\u043e \u043e\u0441\u0442\u0430\u043d\u043e\u0432\u043a\u0438 \u0441\u043e\u0445\u0440\u0430\u043d\u0435\u043d\u043e.';
    else if (cursor.status === 'completed') displayStatus = '\u041f\u0440\u0438\u043c\u0435\u0440 \u0437\u0430\u0432\u0435\u0440\u0448\u0451\u043d. \u041c\u043e\u0436\u043d\u043e \u0432\u044b\u0431\u0440\u0430\u0442\u044c \u0441\u043b\u0435\u0434\u0443\u044e\u0449\u0438\u0439.';
    else if (entry.limit_reached) displayStatus = '\u0414\u043e\u0441\u0442\u0438\u0433\u043d\u0443\u0442 \u043f\u0440\u0435\u0434\u0435\u043b \u0434\u0435\u0439\u0441\u0442\u0432\u0438\u0439 \u0434\u043b\u044f \u044d\u0442\u043e\u0433\u043e \u043f\u0440\u0438\u043c\u0435\u0440\u0430. \u041c\u043e\u0436\u043d\u043e \u044f\u0432\u043d\u043e \u0432\u044b\u0431\u0440\u0430\u0442\u044c \u043d\u043e\u0432\u044b\u0439.';
    else displayStatus = '\u041e\u0434\u0438\u043d \u0432\u043e\u043f\u0440\u043e\u0441 \u0437\u0430 \u0440\u0430\u0437. \u041c\u043e\u0436\u043d\u043e \u043f\u043e\u043f\u0440\u043e\u0441\u0438\u0442\u044c \u043e\u0431\u044a\u044f\u0441\u043d\u0438\u0442\u044c \u043f\u0440\u0430\u0432\u0438\u043b\u043e \u0438\u043b\u0438 \u043f\u043e\u043a\u0430\u0437\u0430\u0442\u044c \u0442\u043e\u043b\u044c\u043a\u043e \u0442\u0435\u043a\u0443\u0449\u0438\u0439 \u0448\u0430\u0433.';
    $('#autonomous-division-status').textContent = displayStatus;
    $('#autonomous-division-example').textContent = cursor ? `${cursor.dividend} : ${cursor.divisor} · Разряд ${cursor.question_number} из ${cursor.question_count}` : '';
    $('#autonomous-division-prompt').hidden = !entry?.prompt;
    $('#autonomous-division-prompt').textContent = entry?.prompt || '';
    $('#autonomous-division-answer-form').hidden = !(resumed && !entry.limit_reached);
    $('#autonomous-division-start').hidden = !canStart;
    $('#autonomous-division-explain').hidden = !(resumed && !entry.limit_reached);
    $('#autonomous-division-show-step').hidden = !(resumed && !entry.limit_reached);
    $('#autonomous-division-pause').hidden = !(resumed && !entry.limit_reached);
    $('#autonomous-division-resume').hidden = !(ready && (entry.resume_required || cursor.status === 'paused'));
    $('#autonomous-division-next').hidden = !(ready && cursor.status === 'completed');
    $('#autonomous-division-switch').hidden = !(ready && cursor.status !== 'completed');
    const disabled = !autonomousAvailable() || !!pending || !!entry?.loading || recoveryBlocksMessages();
    $$('#autonomous-division-panel input, #autonomous-division-panel select, #autonomous-division-panel button')
      .forEach(field => { field.disabled = disabled; });
  }
  async function refreshAutonomous() {
    const mode = $('#chat-mode').value;
    if (!autonomousAvailable() || !state.learnerId || mode !== 'autonomous_division' ||
        recoveryBlocksMessages() || state.pendingMessages.has(state.learnerId)) return null;
    const learnerId = state.learnerId, key = autonomousKey(), token = state.token;
    const revision = ++guidedViewRevision, viewRevision = state.viewRevision;
    const session = state.learningSessionsByLearner.get(learnerId);
    const sessionIdentity = JSON.stringify([session?.learning_session_id, session?.status, session?.session_mode]);
    const query = new URLSearchParams({ topic_id: guidedTopic, protocol: autonomousProtocol });
    if (session?.status === 'active') query.set('learning_session_id', session.learning_session_id);
    const current = () => revision === guidedViewRevision && token === state.token && learnerId === state.learnerId &&
      viewRevision === state.viewRevision && $('#chat-mode').value === mode &&
      JSON.stringify([state.learningSessionsByLearner.get(learnerId)?.learning_session_id,
        state.learningSessionsByLearner.get(learnerId)?.status,
        state.learningSessionsByLearner.get(learnerId)?.session_mode]) === sessionIdentity &&
      !state.pendingMessages.has(learnerId);
    autonomousContexts.set(key, { loading: true }); renderLearningSession();
    try {
      const data = await request(`/learners/${encodeURIComponent(learnerId)}/guided-division?${query}`);
      if (!current()) return null;
      autonomousContexts.set(key, data); renderLearningSession(); return data;
    } catch (error) {
      if (!current()) return null;
      if (autonomousAccessDenied(error)) state.features.autonomous_division = false;
      autonomousContexts.set(key, { error: errorText(error) }); renderLearningSession(); return null;
    }
  }
  function sendAutonomous(operation, value) {
    const learnerId = state.learnerId, entry = autonomousContexts.get(autonomousKey());
    if (!autonomousAvailable() || !learnerId || recoveryBlocksMessages() || state.pendingMessages.has(learnerId) || entry?.loading || entry?.error) return;
    const action = { operation };
    if (operation !== 'autonomous_division_start') {
      if (!entry?.available || !entry.state?.state_id) return;
      action.expected_state_id = entry.state.state_id;
    }
    if (['autonomous_division_start', 'autonomous_division_next', 'autonomous_division_switch'].includes(operation)) {
      action.divisor_digits = Number($('#autonomous-division-digits').value);
    }
    if (operation === 'autonomous_division_answer') action.value = value;
    const labels = {
      autonomous_division_start: 'Начать новый пример.',
      autonomous_division_answer: `Мой ответ на шаг: ${value}.`,
      autonomous_division_explain: 'Объясни правило текущего шага.',
      autonomous_division_show_step: 'Покажи только текущий шаг.',
      autonomous_division_pause: 'Сделаю паузу.',
      autonomous_division_resume: 'Продолжу сохранённый пример.',
      autonomous_division_next: 'Перейду к следующему примеру.',
      autonomous_division_switch: 'Явно прерву этот пример и выберу новый.'
    };
    if (state.learningSessionsByLearner.get(learnerId)?.status === 'completed') {
      state.chatByLearner.delete(learnerId); renderChatHistory(learnerId);
    }
    state.chatTopicsByLearnerSubject.set(`${learnerId}:math`, guidedTopic);
    state.pendingMessages.set(learnerId, { content: labels[operation], learning_action: Object.freeze(action),
      client_message_id: crypto.randomUUID(), client_session_id: crypto.randomUUID(),
      subject_id: 'math', topic_id: guidedTopic, session_mode: 'autonomous_division' });
    updateChat('user', labels[operation]); sendPendingMessage();
  }
  async function returnFromChat() {
    const entry = guidedContexts.get(canonicalGuidedKey());
    if (chatReturnAttempt || !canReturnFromChat() || !usableGuidedBookmark(entry)) return;
    const attempt = {}, prior = bookmarkIdentity(entry);
    chatReturnAttempt = attempt; renderLearningSession();
    try {
      const data = await refreshGuided();
      if (chatReturnAttempt !== attempt || !canReturnFromChat()) return;
      if (!usableGuidedBookmark(data)) { toast('Сохранённый шаг сейчас недоступен. Можно продолжить разговор.'); return; }
      if (bookmarkIdentity(data) !== prior) { toast('Сохранённый шаг изменился. Проверь пример и нажми ещё раз.'); return; }
      state.chatTopicsByLearnerSubject.set(`${state.learnerId}:math`, guidedTopic);
      if (data.active_learning_session_id) state.learningSessionsByLearner.set(state.learnerId, {
        learning_session_id: data.active_learning_session_id, topic_id: guidedTopic, topic_title: guidedTopicTitle, subject_id: 'math', status: 'active'
      });
      guidedViewRevision++;
      $('#chat-mode').value = 'division_guided'; renderLearningSession();
      sendGuided('division_guided_resume');
    } finally {
      if (chatReturnAttempt === attempt) { chatReturnAttempt = null; renderLearningSession(); }
    }
  }
  function sendGuided(operation, value) {
    const learnerId = state.learnerId, entry = guidedContexts.get(guidedKey());
    if (!entry?.available || recoveryBlocksMessages() || state.pendingMessages.has(learnerId) || entry.resume_required && operation !== 'division_guided_resume') return;
    const action = { operation, expected_state_id: entry.guided_division.state_id };
    if (operation === 'division_guided_answer') action.value = value;
    if (operation === 'division_guided_resume' && entry.origin === 'approved_memory') action.source_learning_session_id = entry.source_learning_session_id;
    const content = operation === 'division_guided_answer' ? `Мой ответ на шаг: ${value}.` : ({division_guided_hint:'Хочу подсказку к этому шагу.', division_guided_pause:'Сделаем паузу.', division_guided_resume:'Продолжим сохранённый пример.'})[operation];
    if (state.learningSessionsByLearner.get(learnerId)?.status === 'completed') { state.chatByLearner.delete(learnerId); renderChatHistory(learnerId); }
    state.pendingMessages.set(learnerId, { content, learning_action: Object.freeze(action), client_message_id: crypto.randomUUID(), client_session_id: crypto.randomUUID(), subject_id: 'math', topic_id: guidedTopic });
    updateChat('user', content); sendPendingMessage();
  }
  function resetLearningAction() {
    $('#learning-action-form').reset(); $('#chat-mode').value = 'chat';
    $('#learning-action-error').hidden = true; $('#learning-action-error').textContent = '';
    $('#action-code-count').textContent = '0 из 4000 символов';
  }
  function chatTopicSubject(topic) {
    const id = topic?.topic_id || topic?.id || '';
    if (id.startsWith('programming.python.')) return 'python';
    if (id.startsWith('programming.scratch.')) return 'scratch';
    return topic?.subject_id || id.split('.')[0];
  }
  function renderChatTopicOptions() {
    const select = $('#chat-topic'), session = state.learningSessionsByLearner.get(state.learnerId), pending = state.pendingMessages.get(state.learnerId);
    const active = session?.status === 'active';
    $$('#chat-subject option[data-restored-subject]').forEach(option => { if (!active || option.value !== session.subject_id) option.remove(); });
    if (active && session.subject_id && ![...$('#chat-subject').options].some(option => option.value === session.subject_id)) {
      const option = new Option(subjectTitles[session.subject_id] || 'Учебное занятие', session.subject_id);
      option.dataset.restoredSubject = 'true'; $('#chat-subject').add(option);
    }
    if (active && session.subject_id) $('#chat-subject').value = session.subject_id;
    if (pending?.subject_id) $('#chat-subject').value = pending.subject_id;
    const subject = $('#chat-subject').value, key = `${state.learnerId}:${subject}`;
    const matches = topic => chatTopicSubject(topic) === subject || subject === 'programming' && ['python', 'scratch'].includes(chatTopicSubject(topic));
    const goal = state.dashboard?.profile?.goal;
    const candidates = state.topics.filter(matches);
    if (goal?.topic_id && goal.subject_id && matches(goal) && !candidates.some(topic => (topic.topic_id || topic.id) === goal.topic_id)) candidates.unshift({ ...goal, title: goal.topic });
    select.replaceChildren(new Option('Общая беседа по предмету', subject));
    candidates.forEach(topic => select.add(new Option(`${topicTitle(topic)}${topic.grade ? ` · ${topic.grade} класс` : ''}`, topic.topic_id || topic.id)));
    const chosen = active ? session.topic_id : pending?.topic_id || state.chatTopicsByLearnerSubject.get(key) || (goal?.topic_id && matches(goal) ? goal.topic_id : subject);
    if (chosen && ![...select.options].some(option => option.value === chosen) && (active || chosen === guidedTopic && ['division_guided', 'autonomous_division'].includes($('#chat-mode').value))) {
      select.add(new Option(chosen === guidedTopic ? guidedTopicTitle : topicTitle(session), chosen));
    }
    select.value = [...select.options].some(option => option.value === chosen) ? chosen : subject;
    select.disabled = active || !!pending || recoveryBlocksMessages();
  }
  function renderLearningAction(pending) {
    const subject = $('#chat-subject').value;
    const session = state.learningSessionsByLearner.get(state.learnerId);
    const autonomousOption = $('#chat-mode option[value="autonomous_division"]');
    const autonomousEnabled = autonomousAvailable();
    const activeAutonomous = session?.status === 'active' && session.session_mode === 'autonomous_division';
    autonomousOption.hidden = !autonomousEnabled && session?.session_mode !== 'autonomous_division';
    autonomousOption.disabled = !autonomousEnabled && session?.session_mode !== 'autonomous_division';
    $$('#chat-mode option').forEach(option => {
      option.disabled = option.value === 'print_output' ? !['python', 'programming'].includes(subject) : option.value !== 'chat' && subject !== 'math';
      if (option.value === 'division_guided' && state.learningSessionsByLearner.get(state.learnerId)?.status === 'active' && $('#chat-topic').value !== guidedTopic) option.disabled = true;
      if (session?.status === 'active' && session.session_mode === 'autonomous_division' && option.value !== 'autonomous_division') option.disabled = true;
    });
    autonomousOption.disabled = !autonomousEnabled;
    if ($('#chat-mode').selectedOptions[0]?.disabled && !pending && !activeAutonomous) $('#chat-mode').value = 'chat';
    const mode = $('#chat-mode').value, isAction = mode !== 'chat';
    $('#chat-form').hidden = isAction; $('#learning-action-panel').hidden = !isAction;
    $('#learning-action-availability').hidden = subject !== 'scratch';
    $('#action-division-fields').hidden = !['division_check', 'division_places', 'division_guided'].includes(mode);
    $('#action-quotient-field').hidden = mode !== 'division_check';
    $('#action-practice-fields').hidden = mode !== 'division_practice';
    $('#action-print-fields').hidden = mode !== 'print_output';
    $('#learning-action-title').textContent = actionLabels[mode] || '';
    $('#learning-action-form').hidden = mode === 'autonomous_division';
    $('#send-learning-action').textContent = pending?.sending ? 'Проверяем…' : mode === 'division_guided' ? 'Начать новый пример' : actionLabels[mode] || 'Выполнить';
    $('#learning-action-hint').textContent = {
      division_check: 'Покажу результат и проверку умножением. Можно указать свой ответ. Для деления с остатком покажу остаток.',
      division_places: 'Покажу всё частное и значение каждой его цифры.',
      division_practice: 'Деление без остатка. В частном три цифры, ноль в десятках и ненулевые единицы. Ответ останется тебе.',
      division_guided: 'По одному шагу, без готового ответа. Поддерживается положительное деление без остатка. Проверка шага не означает освоение темы.',
      autonomous_division: 'Примеры и объяснения рассчитаны кодом. Доступны положительные делимые до 999999 и делители от 1 до 99. Можно попросить правило или показать один шаг.',
      print_output: 'Покажу точные символы вывода. Поддерживаются до 8 вызовов print со строками, целыми числами, True, False, None и параметрами sep и end. Выражения и переменные здесь не поддерживаются.'
    }[mode] || '';
    $('#chat-mode').disabled = !!pending || recoveryBlocksMessages() || activeAutonomous;
    $$('#learning-action-form input, #learning-action-form select, #learning-action-form textarea, #learning-action-form button').forEach(field => { field.disabled = !!pending || recoveryBlocksMessages(); });
    renderGuided(pending);
    renderAutonomous(pending);
    renderChatReturn(pending);
  }
  function renderLearningSession() {
    const activeSession = state.learningSessionsByLearner.get(state.learnerId);
    if (activeSession?.status === 'active' && activeSession.session_mode === 'autonomous_division') $('#chat-mode').value = 'autonomous_division';
    renderChatTopicOptions();
    const session = state.learningSessionsByLearner.get(state.learnerId), pending = state.pendingMessages.get(state.learnerId);
    const recovery = sessionRecovery.get(state.learnerId), blocked = recoveryBlocksMessages();
    const title = session ? topicTitle({ ...session, topic_id: session.topic_id || session.subject_id }) : '';
    $('#learning-session-status').textContent = session?.session_mode === 'autonomous_division' ? `${title} · Самостоятельная практика. Прогресс сохраняется без подтверждения памяти.` : session?.status === 'active' ? `${title} · Занятие идёт. После завершения диалог будет сохранён для просмотра учителем.` : session?.ended_elsewhere ? `${title} · Занятие больше не активно. Следующее сообщение начнёт новое.` : session?.status === 'completed' ? `${title} · Занятие завершено. Обновление памяти поставлено в очередь.` : `${subjectTitles[$('#chat-subject').value] || 'Учебное занятие'} · Занятие начнётся с первого вопроса.`;
    const notes = [];
    if (sessionClosures.has(state.learnerId)) notes.push('Сохраняем завершение занятия…');
    else if (recovery?.loading) notes.push('Восстанавливаем занятие и переписку…');
    else if (recovery?.error) notes.push('Не удалось проверить текущее занятие. Нажми «Обновить занятие», чтобы проверить ещё раз.');
    else if (session?.status === 'active' && recovery?.unresolved_status === 'pending') notes.push('Предыдущий ответ ещё готовится. Обнови занятие, чтобы проверить результат. Новый вопрос пока недоступен.');
    else if (session?.status === 'active' && recovery?.unresolved_status === 'unknown_outcome') notes.push('Результат предыдущего запроса неизвестен. Можно обновить занятие или завершить его. Запрос повторно не отправляется.');
    if (recovery?.history_truncated) notes.push('Показана последняя часть переписки. Ранние сообщения сохранены.');
    $('#learning-session-recovery-note').textContent = notes.join(' '); $('#learning-session-recovery-note').hidden = !notes.length;
    $('#refresh-learning-session').disabled = !state.learnerId || !!recovery?.loading || !!pending || sessionClosures.has(state.learnerId);
    $('#complete-learning-session').hidden = session?.status !== 'active';
    $('#complete-learning-session').disabled = !!pending && !pending.terminal || !!recovery?.loading || !!recovery?.error || recovery?.unresolved_status === 'pending' || sessionClosures.has(state.learnerId);
    $('#chat-subject').disabled = session?.status === 'active' || !!pending || blocked;
    $('#send-chat').disabled = !!pending || blocked; $('#chat-input').disabled = !!pending || blocked;
    $('#chat-retry').hidden = !pending?.error; $('#chat-error').textContent = pending?.error || ''; $('#retry-chat').hidden = !!pending?.terminal;
    renderLearningAction(pending);
    if (state.features.daily_checkin) renderDailyCheckin();
  }
  async function sendPendingMessage() {
    const learnerId = state.learnerId, pending = state.pendingMessages.get(learnerId), token = state.token;
    if (!pending || pending.sending) return;
    if (!autonomousAvailable() && (pending.session_mode === 'autonomous_division' ||
        state.learningSessionsByLearner.get(learnerId)?.session_mode === 'autonomous_division')) {
      pending.terminal = true; pending.error = autonomousUnavailableMessage; renderLearningSession(); return;
    }
    let ordinaryReplyReady = false;
    pending.sending = true; pending.error = null; renderLearningSession(); $('#send-chat').textContent = 'Ищем объяснение…';
    try {
      let session = state.learningSessionsByLearner.get(learnerId);
      if (!session || session.status !== 'active') {
        session = await request(`/learners/${encodeURIComponent(learnerId)}/learning-sessions`, { method: 'POST', body: { topic_id: pending.topic_id || pending.subject_id, client_session_id: pending.client_session_id, mode: pending.session_mode || 'standard' } });
        if (state.token !== token) return;
        session.subject_id = pending.subject_id; state.learningSessionsByLearner.set(learnerId, session);
        sessionRecovery.set(learnerId, { loading:false, unresolved_status:null, history_truncated:false });
      }
      const body = { model: 'teachcopilot-rag', learning_session_id: session.learning_session_id, client_message_id: pending.client_message_id, messages: pending.learning_action ? [] : [{ role: 'user', content: pending.content }], metadata: { subject_id: session.subject_id || pending.subject_id } };
      if (!pending.learning_action && $('#chat-guided-lesson')?.checked) body.metadata.lesson_mode = 'guided';
      if (!pending.learning_action && ['tail', 'personal_memory', 'personal_graph'].includes(pending.memory_method)) body.metadata.memory_method = pending.memory_method;
      if (!pending.learning_action && pending.checkin_id) body.metadata.checkin_id = pending.checkin_id;
      if (session.session_mode === 'autonomous_division') body.learning_protocol = autonomousProtocol;
      if (pending.learning_action) body.learning_action = pending.learning_action;
      const data = await request('/v1/chat/completions', { method: 'POST', body });
      if (state.token !== token) return;
      const message = data.choices?.[0]?.message?.content;
      if (!message) throw new Error('В ответе нет объяснения. Повторите этот же вопрос, чтобы проверить результат запроса.');
      guidedViewRevision++; chatReturnAttempt = null;
      const guideKey = `${learnerId}:${session.topic_id}`;
      if (data.learning_protocol === autonomousProtocol) {
        const cursor = data.autonomous_division;
        autonomousContexts.set(`${learnerId}:${guidedTopic}`, { available: !!cursor, reason: cursor ? null : 'no_saved_autonomous_step',
          state: cursor || null, prompt: cursor ? message : '', resume_required: false, limit_reached: data.limit_reached === true });
      }
      else if (data.guided_division) guidedContexts.set(guideKey, { available: data.guided_division.status !== 'completed', origin: 'current_session', guided_division: data.guided_division, source_learning_session_id: session.learning_session_id, prompt: message });
      else { guidedContexts.delete(guideKey); ordinaryReplyReady = true; }
      state.pendingMessages.delete(learnerId);
      if (state.learnerId === learnerId) updateChat('assistant', message, data.citations || data.sources || [], data.learning_tool);
      else { const history = state.chatByLearner.get(learnerId) || []; history.push({ role: 'assistant', content: message, tool: data.learning_tool }); state.chatByLearner.set(learnerId, history); }
      if (!pending.learning_action && data.answer_routing?.reason === 'guided_lesson') refreshGuidedLessonState();
    } catch (error) {
      if (state.token === token) {
        if ((pending.session_mode === 'autonomous_division' || state.learningSessionsByLearner.get(learnerId)?.session_mode === 'autonomous_division') && autonomousAccessDenied(error)) {
          state.features.autonomous_division = false;
          pending.terminal = true; pending.error = autonomousUnavailableMessage;
        } else if (pending.learning_action && ([400, 422].includes(error.status) || error.status === 409 &&
            /^(division_guided_|autonomous_division_)/.test(pending.learning_action.operation) &&
            !/automatic retry is disabled|already processing|previous message outcome is unavailable/.test(error.detail || ''))) {
          state.pendingMessages.delete(learnerId);
          const history = state.chatByLearner.get(learnerId) || []; history.pop(); state.chatByLearner.set(learnerId, history);
          if (state.learnerId === learnerId) {
            renderChatHistory(learnerId); $('#learning-action-error').textContent = error.detail || errorText(error); $('#learning-action-error').hidden = false;
            if (error.status === 409) {
              $('#learning-action-error').textContent = 'Состояние примера изменилось. Обнови его перед следующим действием.';
              if (pending.session_mode === 'autonomous_division') await refreshAutonomous(); else await refreshGuided();
            }
          }
        } else {
          pending.terminal = error.status === 409 && /automatic retry is disabled/.test(error.detail || '');
          pending.error = pending.terminal ? 'Исход предыдущего запроса неизвестен. Завершите занятие; новый оплачиваемый запрос автоматически не отправляется.' : `${errorText(error)} Можно повторно проверить этот же вопрос.`;
        }
        toast(errorText(error));
      }
    }
    finally {
      pending.sending = false;
      if (state.token === token && state.learnerId === learnerId) {
        $('#send-chat').textContent = 'Отправить вопрос'; renderLearningSession(); if (ordinaryReplyReady) refreshGuided();
        if (state.features?.conversation_memory) loadConversationMemory();
        if (state.features?.daily_checkin && (pending.checkin_id || ordinaryReplyReady)) loadDailyCheckin();
      }
    }
  }

  async function loginWith(path, body, headers = {}) {
    if (loginBusy) return;
    loginBusy = true;
    const button = $('#login-form button[type="submit"]'), errorNode = $('#login-error');
    errorNode.hidden = true;
    $$('#login-form button, #login-form input').forEach(field => { field.disabled = true; });
    button.textContent = 'Входим…';
    try {
      const data = await request(path, { method: 'POST', body, headers });
      state.token = data.access_token; sessionStorage.setItem(tokenKey, state.token);
      await boot();
    } catch (error) {
      errorNode.textContent = path.startsWith('/auth/demo/')
        ? 'Демонстрационный вход недоступен. Можно войти по выданной учётной записи.' : errorText(error);
      errorNode.hidden = false;
    }
    finally {
      loginBusy = false;
      $$('#login-form button, #login-form input').forEach(field => { field.disabled = false; });
      button.textContent = 'Войти';
    }
  }
  $('#login-form').addEventListener('submit', event => {
    event.preventDefault();
    loginWith('/auth/login', { email: $('#email').value.trim(), password: $('#password').value });
  });
  ['teacher', 'student'].forEach(role => $(`#login-as-${role}`).addEventListener('click', () => {
    loginWith(`/auth/demo/${role}`, {}, { 'X-TeachCopilot-Demo': '1' });
  }));
  $('#logout').addEventListener('click', async () => { try { await request('/auth/logout', { method: 'POST' }); } catch { /* local session is still cleared */ } signOutLocal(); });
  $('#display-timezone').addEventListener('change', () => {
    const custom = $('#display-timezone').value === 'custom';
    $('#custom-timezone').hidden = !custom; $('#custom-timezone-label').hidden = !custom;
    if (custom) $('#custom-timezone').focus();
  });
  $('#timezone-form').addEventListener('submit', event => {
    event.preventDefault();
    busy($('#save-timezone'), async () => {
      const zone = $('#display-timezone').value === 'custom' ? $('#custom-timezone').value.trim() : $('#display-timezone').value;
      try { new Intl.DateTimeFormat('ru', { timeZone: zone }); } catch { $('#timezone-status').textContent = 'Укажите действующий часовой пояс IANA, например Asia/Tomsk.'; return; }
      const token = state.token;
      const data = await request('/auth/preferences', { method: 'PATCH', body: { display_timezone: zone } });
      if (token !== state.token) return;
      state.profile = { ...state.profile, ...(data.profile || {}), display_timezone: data.profile?.display_timezone || zone };
      renderTimezonePreference();
      $('#timezone-status').textContent = 'Часовой пояс отображения сохранён. Границы учебных дней ученика не изменились.';
      if (state.dashboard) renderDashboard(state.dashboard);
      if (learningArchive && archiveIsCurrent(learningArchive)) renderLearningArchive();
      const conversation = conversationViews.get(state.learnerId);
      if (conversation?.hierarchy) {
        renderConversationMemory(conversation.hierarchy);
        $('#conversation-memory-status').textContent = `Учебные дни: ${conversation.hierarchy.learning_timezone || 'Asia/Tomsk'}. Часовой пояс отображения: ${displayTimezone()}.`;
      }
      if (ownArchiveViews.has(state.learnerId)) renderOwnConversationHistory();
      if (state.account?.role === 'teacher') await loadMemory();
    });
  });
  $('#refresh-conversation-memory').addEventListener('click', loadConversationMemory);
  $('#refresh-memory-diagnostics').addEventListener('click', loadMemoryDiagnostics);
  $('#memory-diagnostics-form').addEventListener('submit', event => {
    event.preventDefault();
    busy($('#run-memory-diagnostics'), async () => {
      const learnerId = state.learnerId, token = state.token, revision = state.viewRevision;
      if (!learnerId || state.account?.role !== 'teacher') throw new Error('Сначала выберите ученика.');
      const query = $('#diagnostics-query').value.trim();
      if (!query) throw new Error('Введите пробный вопрос.');
      if (query.length > 2000) throw new Error('Вопрос длиннее 2000 символов.');
      const params = new URLSearchParams({ q: query, mode: $('#diagnostics-mode').value });
      const budget = $('#diagnostics-budget').value.trim();
      if (budget) params.set('budget', budget);
      const data = await request(`/learners/${encodeURIComponent(learnerId)}/memory/diagnostics/retrieval?${params}`);
      if (token === state.token && revision === state.viewRevision && learnerId === state.learnerId && state.account?.role === 'teacher') {
        renderDiagnosticsRetrieval(data);
      }
    });
  });
  $('#own-conversation-history').addEventListener('toggle', () => { if ($('#own-conversation-history').open) loadOwnConversationHistory(); });
  $('#refresh-own-conversation-history').addEventListener('click', () => loadOwnConversationHistory(false, true));
  $('#older-own-conversation-history').addEventListener('click', () => loadOwnConversationHistory(true));
  document.addEventListener('visibilitychange', () => {
    const card = $('#daily-checkin'), view = dailyCheckins.get(state.learnerId);
    if (document.visibilityState === 'hidden' || card.hidden || !currentDailyCheckin(view)) return;
    const bounds = card.getBoundingClientRect();
    if (bounds.bottom > 0 && bounds.top < window.innerHeight && bounds.right > 0 && bounds.left < window.innerWidth) markDailyCheckinShown(view);
  });
  $('#skip-daily-checkin').addEventListener('click', () => busy($('#skip-daily-checkin'), async () => {
    const view = dailyCheckins.get(state.learnerId);
    if (!currentDailyCheckin(view) || !view.data?.available) return;
    view.skipping = true; renderDailyCheckin();
    try {
      const data = await request(`/learners/${encodeURIComponent(view.learnerId)}/checkin/${encodeURIComponent(view.data.checkin_id)}/skip`, { method:'POST', body:{} });
      if (currentDailyCheckin(view)) { view.data = data.checkin || data; view.error = ''; }
    } catch (error) { if (currentDailyCheckin(view)) view.error = `Не удалось сохранить пропуск. ${errorText(error)}`; }
    finally { view.skipping = false; if (currentDailyCheckin(view)) renderDailyCheckin(); }
  }));
  $('#daily-checkin-form').addEventListener('submit', async event => {
    event.preventDefault();
    const view = dailyCheckins.get(state.learnerId), content = $('#daily-checkin-answer').value.trim();
    if (!currentDailyCheckin(view) || !view.data?.available || view.skipping || !content || $('#daily-checkin').hidden || state.pendingMessages.has(state.learnerId) || recoveryBlocksMessages()) return;
    $('#answer-daily-checkin').disabled = true;
    if (!await markDailyCheckinShown(view, true) || !currentDailyCheckin(view)) { renderDailyCheckin(); return; }
    if (state.pendingMessages.has(state.learnerId) || recoveryBlocksMessages() || state.learningSessionsByLearner.get(state.learnerId)?.session_mode === 'autonomous_division') { renderDailyCheckin(); return; }
    $('#chat-mode').value = 'chat';
    state.pendingMessages.set(state.learnerId, { content, client_message_id:crypto.randomUUID(), client_session_id:crypto.randomUUID(), subject_id:$('#chat-subject').value, topic_id:$('#chat-topic').value, memory_method:'tail', checkin_id:view.data.checkin_id });
    updateChat('user', content); renderLearningSession(); sendPendingMessage();
  });
  $('#learner-filter').addEventListener('input', filterRoster);
  $('#retry-load').addEventListener('click', () => state.learnerId ? selectLearner(state.learnerId) : loadLearners());
  $('#zpd-help').addEventListener('click', () => { const box = $('#zpd-explainer'), open = box.hidden; box.hidden = !open; $('#zpd-help').setAttribute('aria-expanded', String(open)); });
  $$('.mobile-tabs button').forEach(button => button.addEventListener('click', () => { $$('.mobile-tabs button').forEach(b => b.classList.toggle('active', b === button)); $('.workspace-grid').dataset.mobilePanel = button.dataset.panel; }));
  $('#task-form').addEventListener('submit', event => { event.preventDefault(); const button = $('#create-task'); busy(button, async () => { if (!state.learnerId) throw new Error('Сначала выберите ученика.'); const topic = $('#topic-select').value || null; if (!topic) throw new Error('Выберите тему задания.'); button.textContent = 'Готовим…'; const mode = $('#task-mode').value, learnerId = state.learnerId, viewRevision = state.viewRevision; const current = state.nextStepsByLearner.get(learnerId); const body = { learner_id: learnerId, topic_id: topic, count: Number($('#task-count').value), mode }; if (current?.useForTask && current.result?.topic_id === topic) body.next_step_id = current.result.next_step_id; const data = await request('/task/design', { method: 'POST', body }); if (viewRevision !== state.viewRevision) return; if (current) current.useForTask = false; renderTask(data); toast('Черновик заданий готов к проверке'); }); });
  $('#request-next-step').addEventListener('click', () => {
    const button = $('#request-next-step'); if (button.disabled) return;
    const learnerId = state.learnerId, viewRevision = state.viewRevision, current = state.nextStepsByLearner.get(learnerId);
    if (current?.job_id && !current.finished) { button.disabled = true; pollNextStep(learnerId, current.job_id, viewRevision); return; }
    busy(button, async () => {
      const topic = $('#topic-select').value; if (!learnerId || !topic) throw new Error('Выберите ученика и тему занятия.');
      const method = $('#memory-method').value; button.textContent = 'Ставим в очередь…';
      const submitting = { submitting: true, statusText: 'Ставим рекомендацию в очередь…' }, token = state.token;
      state.nextStepsByLearner.set(learnerId, submitting);
      let job;
      try { job = await request(`/learners/${encodeURIComponent(learnerId)}/next-step`, { method: 'POST', body: { topic_id: topic, method } }); }
      catch (error) { if (state.token === token && state.nextStepsByLearner.get(learnerId) === submitting) { if (current) state.nextStepsByLearner.set(learnerId, current); else state.nextStepsByLearner.delete(learnerId); } throw error; }
      if (state.token !== token) return;
      state.nextStepsByLearner.set(learnerId, { job_id: job.job_id, topic_id: topic, method, statusText: 'Рекомендация в очереди.' });
      if (viewRevision !== state.viewRevision) return;
      renderNextStep(); await pollNextStep(learnerId, job.job_id, viewRevision);
    });
  });
  $('#refresh-memory').addEventListener('click', loadMemory);
  $('#topic-select').addEventListener('change', () => { const current = state.nextStepsByLearner.get(state.learnerId); if (current) current.useForTask = false; loadMemory(); });
  $('#show-answers').addEventListener('change', () => { if (state.task) renderTask(state.task); });
  $('#observation-form').addEventListener('submit', event => { event.preventDefault(); const button = $('#save-observation'); busy(button, async () => { const topic_id = $('#observation-topic').value, task_id = $('#observation-task').value.trim(), assessment_pair_id = $('#assessment-pair').value.trim(); if (!topic_id) throw new Error('Выберите тему наблюдения.'); if (!task_id) throw new Error('Добавьте короткое название задания.'); button.textContent = 'Сохраняем…'; const body = { expected_revision: state.revision || 1, topic_id, task_id, difficulty: $('#observation-difficulty').value, solved: $('#solved').checked, support_level: $('#support-level').value, notes: $('#observation-notes').value.trim() || undefined }; if (assessment_pair_id) body.assessment_pair_id = assessment_pair_id; const data = await request(`/learners/${encodeURIComponent(state.learnerId)}/observations`, { method: 'POST', body }); state.revision = data.revision; $('#observation-notes').value = ''; $('#observation-task').value = ''; toast('Наблюдение сохранено'); await selectLearner(state.learnerId); }); });
  $('#lesson-form').addEventListener('submit', event => { event.preventDefault(); const button = $('#preview-lesson'); busy(button, async () => { const notes = $('#lesson-notes').value.trim(); if (!notes) throw new Error('Добавьте заметку о занятии.'); button.textContent = 'Готовим предложение…'; const data = await request('/learner/update', { method: 'POST', body: { notes, learner_ids: [state.learnerId], apply: false } }); addProposalSummary(data); $('#proposal-result').scrollIntoView({ block: 'nearest', behavior: 'smooth' }); }); });
  $('#edit-profile').addEventListener('click', () => $('#edit-dialog').showModal());
  $('#edit-form').addEventListener('submit', event => { if (event.submitter?.value === 'cancel') return; event.preventDefault(); const button = $('#save-profile'); busy(button, async () => { const p = state.dashboard.profile, rag = p.rag_context || {}; const card = structuredClone(p); card.rag_context = { ...rag, current_goal: { ...(rag.current_goal || {}), goal: $('#edit-goal').value.trim() } }; card.interests = $('#edit-interests').value.split(',').map(x => x.trim()).filter(Boolean); await request(`/learners/${encodeURIComponent(state.learnerId)}`, { method: 'PUT', body: { expected_revision: state.revision || 1, card } }); $('#edit-dialog').close(); toast('Профиль сохранён'); await selectLearner(state.learnerId); }); });
  $('#chat-form').addEventListener('submit', event => {
    event.preventDefault(); const learnerId = state.learnerId, input = $('#chat-input'), content = input.value.trim();
    const session = state.learningSessionsByLearner.get(learnerId);
    if (!learnerId || !content || recoveryBlocksMessages() || state.pendingMessages.has(learnerId) ||
        session?.status === 'active' && session.session_mode === 'autonomous_division') return;
    if (state.learningSessionsByLearner.get(learnerId)?.status === 'completed') { state.chatByLearner.delete(learnerId); renderChatHistory(learnerId); }
    const client_message_id = crypto.randomUUID();
    state.pendingMessages.set(learnerId, { content, client_message_id, client_session_id: crypto.randomUUID(), subject_id: $('#chat-subject').value, topic_id: $('#chat-topic').value, memory_method: $('#chat-memory-method').value });
    updateChat('user', content); input.value = ''; sendPendingMessage();
  });
  $('#chat-mode').addEventListener('change', () => {
    guidedViewRevision++; chatReturnAttempt = null; $('#learning-action-error').hidden = true;
    if (['division_guided', 'autonomous_division'].includes($('#chat-mode').value) && state.learningSessionsByLearner.get(state.learnerId)?.status !== 'active') {
      state.chatTopicsByLearnerSubject.set(`${state.learnerId}:math`, guidedTopic);
    }
    if ($('#chat-mode').value === 'autonomous_division') { $('#chat-subject').value = 'math'; $('#chat-topic').value = guidedTopic; }
    renderLearningSession();
    if ($('#chat-mode').value === 'autonomous_division') refreshAutonomous(); else refreshGuided();
  });
  $('#chat-subject').addEventListener('change', () => { guidedViewRevision++; chatReturnAttempt = null; resetLearningAction(); renderLearningSession(); refreshGuided(); });
  $('#chat-topic').addEventListener('change', () => {
    state.chatTopicsByLearnerSubject.set(`${state.learnerId}:${$('#chat-subject').value}`, $('#chat-topic').value);
    guidedViewRevision++; chatReturnAttempt = null; renderLearningSession(); refreshGuided();
  });
  $('#action-code').addEventListener('input', () => { $('#action-code-count').textContent = `${$('#action-code').value.length} из 4000 символов`; });
  $('#learning-action-form').addEventListener('submit', event => {
    event.preventDefault(); const learnerId = state.learnerId, operation = $('#chat-mode').value;
    if (!learnerId || !actionLabels[operation] || recoveryBlocksMessages() || state.pendingMessages.has(learnerId)) return;
    $('#learning-action-error').hidden = true;
    try {
      const action = { operation }; let content;
      const number = (selector, label, min, max) => {
        const value = $(selector).value;
        if (!/^[0-9]+$/.test(value) || Number(value) < min || Number(value) > max) { $(selector).focus(); throw new Error(`${label}: введите целое число от ${min} до ${max}.`); }
        return Number(value);
      };
      if (['division_check', 'division_places', 'division_guided'].includes(operation)) {
        if (operation === 'division_guided') action.operation = 'division_guided_start';
        action.dividend = number('#action-dividend', 'Делимое', operation === 'division_guided' ? 1 : 0, 999999);
        action.divisor = number('#action-divisor', 'Делитель', 1, 99);
        if (operation === 'division_check' && $('#action-quotient').value !== '') action.stated_quotient = number('#action-quotient', 'Мой ответ', 0, 999999);
        content = `${actionLabels[operation]}: ${action.dividend} : ${action.divisor}${action.stated_quotient === undefined ? '' : ` = ${action.stated_quotient}`}.`;
      } else if (operation === 'division_practice') {
        action.divisor_digits = Number($('#action-divisor-digits').value);
        content = `Дать пример: ${$('#action-divisor-digits').selectedOptions[0].textContent}. В частном три цифры и ноль в десятках. Ответ не показывай.`;
      } else {
        action.code = $('#action-code').value;
        if (!action.code.trim() || action.code.length > 4000) throw new Error('Введите код: от 1 до 4000 символов.');
        content = `Покажи точный вывод Python:\n${action.code}`;
      }
      if (state.learningSessionsByLearner.get(learnerId)?.status === 'completed') { state.chatByLearner.delete(learnerId); renderChatHistory(learnerId); }
      state.pendingMessages.set(learnerId, { content, learning_action: Object.freeze(action), client_message_id: crypto.randomUUID(), client_session_id: crypto.randomUUID(), subject_id: $('#chat-subject').value, topic_id: $('#chat-topic').value });
      updateChat('user', content); sendPendingMessage();
    } catch (error) { $('#learning-action-error').textContent = errorText(error); $('#learning-action-error').hidden = false; }
  });
  $('#retry-chat').addEventListener('click', () => busy($('#retry-chat'), sendPendingMessage));
  $('#guided-division-answer-form').addEventListener('submit', event => {
    event.preventDefault(); const text = $('#guided-division-answer').value;
    if (!/^[0-9]{1,6}$/.test(text)) { $('#learning-action-error').textContent = 'Введите одно целое число от 0 до 999999.'; $('#learning-action-error').hidden = false; return; }
    $('#learning-action-error').hidden = true; $('#guided-division-answer').value = ''; sendGuided('division_guided_answer', Number(text));
  });
  $('#guided-division-hint').addEventListener('click', () => sendGuided('division_guided_hint'));
  $('#guided-division-pause').addEventListener('click', () => sendGuided('division_guided_pause'));
  $('#guided-division-resume').addEventListener('click', () => sendGuided('division_guided_resume'));
  $('#guided-division-refresh').addEventListener('click', refreshGuided);
  $('#autonomous-division-answer-form').addEventListener('submit', event => {
    event.preventDefault(); const text = $('#autonomous-division-answer').value;
    if (!/^[0-9]{1,6}$/.test(text)) { $('#learning-action-error').textContent = 'Введи одно целое число от 0 до 999999.'; $('#learning-action-error').hidden = false; return; }
    $('#learning-action-error').hidden = true; $('#autonomous-division-answer').value = '';
    sendAutonomous('autonomous_division_answer', Number(text));
  });
  $('#autonomous-division-start').addEventListener('click', () => sendAutonomous('autonomous_division_start'));
  $('#autonomous-division-explain').addEventListener('click', () => sendAutonomous('autonomous_division_explain'));
  $('#autonomous-division-show-step').addEventListener('click', () => sendAutonomous('autonomous_division_show_step'));
  $('#autonomous-division-pause').addEventListener('click', () => sendAutonomous('autonomous_division_pause'));
  $('#autonomous-division-resume').addEventListener('click', () => sendAutonomous('autonomous_division_resume'));
  $('#autonomous-division-next').addEventListener('click', () => sendAutonomous('autonomous_division_next'));
  $('#autonomous-division-switch').addEventListener('click', () => sendAutonomous('autonomous_division_switch'));
  $('#autonomous-division-refresh').addEventListener('click', refreshAutonomous);
  $('#chat-guided-return-button').addEventListener('click', returnFromChat);
  $('#refresh-learning-session').addEventListener('click', restoreLearningSession);
  $('#learning-archive').addEventListener('toggle', () => {
    if ($('#learning-archive').open && !learningArchive?.loaded) loadLearningArchive();
  });
  $('#refresh-learning-archive').addEventListener('click', () => loadLearningArchive());
  $('#more-learning-sessions').addEventListener('click', () => loadLearningArchive(true));
  $('#older-learning-messages').addEventListener('click', () => loadArchivedMessages(true));
  $('#close-learning-archive').addEventListener('click', () => {
    if (learningArchive && archiveIsCurrent(learningArchive)) { learningArchive.selection = null; renderLearningArchive(); }
  });
  $('#complete-learning-session').addEventListener('click', async () => {
    const learnerId = state.learnerId, session = state.learningSessionsByLearner.get(learnerId), token = state.token;
    const recovery = sessionRecovery.get(learnerId);
    if (!session || session.status !== 'active' || sessionClosures.has(learnerId) || state.pendingMessages.has(learnerId) && !state.pendingMessages.get(learnerId).terminal || !recovery || recovery.loading || recovery.error || recovery.unresolved_status === 'pending') return;
    const attempt = {}; sessionClosures.set(learnerId, attempt); guidedViewRevision++; chatReturnAttempt = null; renderLearningSession();
    try {
      const result = await request(`/learning-sessions/${encodeURIComponent(session.learning_session_id)}/complete`, { method: 'POST', body: {} });
      if (state.token !== token || sessionClosures.get(learnerId) !== attempt) return;
      if (state.learningSessionsByLearner.get(learnerId)?.learning_session_id !== session.learning_session_id) return;
      state.learningSessionsByLearner.set(learnerId, { ...session, status:result.status || 'completed', job_id:result.job_id });
      state.pendingMessages.delete(learnerId); sessionRecovery.set(learnerId, { ...recovery, unresolved_status:null });
      if (state.learnerId === learnerId) toast(session.session_mode === 'autonomous_division' ? '\u0410\u0432\u0442\u043e\u043d\u043e\u043c\u043d\u0430\u044f \u043f\u0440\u0430\u043a\u0442\u0438\u043a\u0430 \u0441\u043e\u0445\u0440\u0430\u043d\u0435\u043d\u0430.' : 'Занятие сохранено. Память обновится в фоне.');
    } catch (error) { if (state.token === token && state.learnerId === learnerId) toast(errorText(error)); }
    finally {
      if (sessionClosures.get(learnerId) === attempt) {
        sessionClosures.delete(learnerId);
        if (state.token === token && state.learnerId === learnerId) {
          renderLearningSession();
          if (session.session_mode === 'autonomous_division') refreshAutonomous(); else refreshGuided();
        }
      }
    }
  });
  // Полный урок (unified application): создание, проверка, подтверждение,
  // прикрепление к занятию, изменения памяти и итоги занятия.
  let currentLesson = null;
  const stageLabels = { not_started: 'не начат', warmup: 'разминка', explanation: 'объяснение', practice: 'практика', check: 'проверка', completed: 'завершён' };

  function lessonTopicId() { return $('#lesson-topic-select').value; }

  async function createFullLesson() {
    const learnerId = state.learnerId;
    if (!learnerId || !lessonTopicId()) { toast('Выберите тему урока.'); return; }
    const minutes = Number($('#lesson-minutes').value || 0);
    if (!(minutes >= 5 && minutes <= 90)) { toast('Длительность урока – от 5 до 90 минут.'); return; }
    $('#lesson-view').hidden = true; currentLesson = null;
    $('#lesson-job-status').textContent = 'Урок ставится в очередь локальной генерации…';
    const queued = await request(`/learners/${encodeURIComponent(learnerId)}/lessons`, { method: 'POST', body: { topic_id: lessonTopicId(), minutes, client_request_id: crypto.randomUUID() } });
    $('#lesson-job-status').textContent = 'Урок в очереди. Это может занять несколько минут.';
    await pollLessonJob(learnerId, queued.job_id, 0);
  }

  async function pollLessonJob(learnerId, jobId, attempt) {
    if (!jobId || attempt > 120) { $('#lesson-job-status').textContent = 'Ожидание генерации превысило лимит. Обновите статус позже.'; return; }
    await new Promise(resolve => setTimeout(resolve, 5000));
    if (state.learnerId !== learnerId) return;
    let job;
    try { job = await request(`/memory/jobs/${encodeURIComponent(jobId)}`); }
    catch (error) { $('#lesson-job-status').textContent = `Статус недоступен: ${errorText(error)}`; return; }
    if (job.status === 'completed') {
      $('#lesson-job-status').textContent = 'Урок создан и сохранён черновиком.';
      const lessonId = job.result?.lesson_id;
      if (lessonId) await openLesson(lessonId);
      else $('#lesson-job-status').textContent = 'Генерация завершилась без идентификатора урока. Проверьте журнал задания.';
      return;
    }
    if (job.status === 'failed' || job.status === 'unknown_outcome') {
      const problems = job.error?.message || job.error || 'причина не указана';
      $('#lesson-job-status').textContent = `Генерация не удалась: ${typeof problems === 'string' ? problems : JSON.stringify(problems)}`;
      return;
    }
    $('#lesson-job-status').textContent = `Генерация урока: ${job.status}…`;
    await pollLessonJob(learnerId, jobId, attempt + 1);
  }

  async function openLesson(lessonId) {
    const learnerId = state.learnerId;
    const lesson = await request(`/learners/${encodeURIComponent(learnerId)}/lessons/${encodeURIComponent(lessonId)}?audience=teacher`);
    currentLesson = lesson;
    $('#lesson-view').hidden = false;
    $('#lesson-revision-label').textContent = lesson.status === 'approved' ? 'Подтверждён' : 'Черновик';
    const validation = lesson.validation || {};
    const problems = Array.isArray(validation.problems) ? validation.problems : [];
    $('#lesson-validation').textContent = problems.length ? `Проверка нашла: ${problems.join('; ')}.` :
      'Автоматическая проверка пройдена. Проверьте содержание и подтвердите урок.';
    $('#lesson-text').textContent = lesson.lesson_text || '(текст урока пуст)';
    $('#lesson-answers-text').textContent = lesson.answers_text || '(раздел ответов не выделен)';
    $('#lesson-answers-details').open = false;
    $('#confirm-lesson').hidden = lesson.status === 'approved';
    $('#confirm-lesson').disabled = false;
    $('#assign-lesson').hidden = lesson.status !== 'approved';
    $('#assign-lesson').disabled = false;
    $('#lesson-confirm-status').textContent = '';
    $('#lesson-assign-status').textContent = '';
  }

  async function confirmLesson() {
    if (!currentLesson?.lesson_id) return;
    const learnerId = state.learnerId;
    const confirmed = await request(`/learners/${encodeURIComponent(learnerId)}/lessons/${encodeURIComponent(currentLesson.lesson_id)}/confirm`, { method: 'POST', body: { expected_revision: currentLesson.revision, request_id: crypto.randomUUID() } });
    // The facade answers the lesson projection flat; the revision is stable
    // on confirm (content changes create a new revision).
    currentLesson = { ...currentLesson, ...(confirmed.lesson || {}), ...(confirmed.lesson ? {} : confirmed),
      revision: confirmed.revision ?? confirmed.lesson?.revision ?? currentLesson.revision,
      status: confirmed.status || confirmed.lesson?.status || 'approved' };
    $('#lesson-revision-label').textContent = 'Подтверждён';
    $('#confirm-lesson').hidden = true;
    $('#assign-lesson').hidden = false;
    $('#lesson-confirm-status').textContent = 'Урок подтверждён. Теперь его можно выдать ученику заданием.';
  }

  async function assignLesson() {
    if (!currentLesson?.lesson_id) return;
    const learnerId = state.learnerId;
    $('#lesson-assign-status').textContent = 'Выдаём задание ученику…';
    const assigned = await request(`/learners/${encodeURIComponent(learnerId)}/lessons/${encodeURIComponent(currentLesson.lesson_id)}/assignments`, { method: 'POST', body: { expected_lesson_revision: currentLesson.revision, request_id: crypto.randomUUID() } });
    const statusLabel = assigned.status === 'started' ? 'задание уже начато учеником' : 'задание ждёт ученика';
    $('#lesson-assign-status').textContent = `Задание выдано (ревизия урока ${assigned.lesson_revision}), ${statusLabel}. Ученик увидит его в списке «Задания от учителя» и начнёт своё занятие.`;
  }

  function resetMemoryReview() {
    state.memoryChanges = null;
    lessonProcessingRequest = null;
    $('#memory-changes-list').replaceChildren();
    $('#memory-changes-status').textContent = '';
    $('#lesson-processing-panel').hidden = true;
    $('#lesson-processing-status').textContent = '';
    $('#lesson-summary-text').textContent = '';
    $('#lesson-provenance').textContent = '';
    $('#lesson-processing-changes').replaceChildren();
  }

  const quotePreviewChars = 200;
  function renderChangeEvidence(changes, linkToSession) {
    const box = el('div', 'memory-change-evidence');
    const seen = new Set();
    for (const change of changes) {
      const evidence = Array.isArray(change.evidence) ? change.evidence : [];
      const refs = (Array.isArray(change.source_refs) ? change.source_refs : []).filter(ref => ref?.source_id);
      for (const item of refs.length ? refs : evidence) {
        // Older personal changes kept the quote only in their evidence list.
        const text = item.text || evidence.find(entry => entry.source_id === item.source_id)?.text;
        const author = { student: 'Ученик', teacher: 'Учитель' }[item.author_role] || 'Источник';
        const key = JSON.stringify([item.source_id, author, text]);
        if (seen.has(key)) continue;
        seen.add(key);
        const quote = text ? `«${text.length > quotePreviewChars ? `${text.slice(0, quotePreviewChars)}…` : text}»` : 'цитата не сохранена';
        box.append(el('blockquote', '', `${author}: ${quote}`));
      }
    }
    if (!seen.size) box.append(el('p', 'change-meta', 'Цитата не сохранена.'));
    const sessionId = changes.find(change => change.session_id)?.session_id;
    if (linkToSession && sessionId) {
      // A link, not a button: it only navigates, and stays usable while a decision is saved.
      const link = el('a', 'text-button', 'Открыть итоги занятия');
      link.href = '#lesson-processing-panel';
      link.addEventListener('click', event => { event.preventDefault(); showLessonProcessing(sessionId); });
      box.append(link);
    }
    return box;
  }

  function groupMemoryChanges(items) {
    const groups = [], replacements = new Map();
    for (const change of items) {
      if (change.reverts_id) continue;
      if (!change.replacement_id) {
        groups.push([change]);
        continue;
      }
      const key = JSON.stringify([change.run_id, change.replacement_id]);
      if (!replacements.has(key)) {
        const group = [];
        groups.push(group);
        replacements.set(key, group);
      }
      replacements.get(key).push(change);
    }
    return groups.flatMap(group => {
      const hasRemoval = group.some(change => change.operation === 'remove');
      const hasAddition = group.some(change => change.operation === 'add' || change.operation === 'update');
      return hasRemoval && hasAddition ? [group] : group.map(change => [change]);
    });
  }

  function renderMemoryChange(changes, listing) {
    const change = changes.find(item => item.status === 'needs_review') ||
      changes.find(item => item.status !== 'reverted') || changes[0];
    const row = el('div', 'memory-change-item');
    if (change.kind === 'academic_candidate') {
      const labels = { error_pattern: 'Типичная ошибка', knowledge_observation: 'Наблюдение', learning_goal: 'Цель' };
      const value = change.proposed_value || {};
      const content = { error_pattern: [value.error_tag, value.note], knowledge_observation: [value.note], learning_goal: [value.goal] };
      const text = content[change.category]?.filter(Boolean).join(' · ');
      row.append(el('strong', '', `Учебная гипотеза · ${labels[change.category] || change.category}`),
        el('p', '', text || 'Текст гипотезы не сохранён.'));
      if (value.topic_id) {
        const catalogTopic = topicById(value.topic_id);
        const topic = el('p', 'change-meta', topicTitle(catalogTopic || value));
        if (!catalogTopic) catalogRequest?.then(() => { topic.textContent = topicTitle(topicById(value.topic_id) || value); });
        row.append(topic);
      }
    } else {
      const labels = { add: 'добавлено', remove: 'убрано', update: 'заменено' };
      let text = `${labels[change.operation] || change.operation}: ${change.value}`;
      if (changes.length > 1) {
        const removed = changes.filter(item => item.operation === 'remove').map(item => item.value).join(', ');
        const added = changes.filter(item => item.operation !== 'remove').map(item => item.value).join(', ');
        text = `заменено: ${removed} → ${added}`;
      }
      row.append(el('strong', '', `Автоматическое личное изменение: ${change.category}`), el('p', '', text));
    }
    const status = change.status === 'reverted' ? 'откат выполнен' : change.status || '–';
    const meta = el('p', 'change-meta', `Статус: ${status}${change.scope ? ` · область: ${change.scope}` : ''}`);
    if (change.reverted_by) meta.append(` · ${change.reverted_by_name || change.reverted_by}`);
    if (change.reverted_at) {
      const time = el('time', '', formatDisplayDate(change.reverted_at, { year: 'numeric', hour: '2-digit', minute: '2-digit' }));
      time.dateTime = change.reverted_at;
      meta.append(' · ', time);
    }
    row.append(meta, renderChangeEvidence(changes, !!listing));
    if (!listing) return row;
    const actions = el('div', 'memory-change-actions');
    const labels = { accept: 'Принять', reject: 'Отклонить', revert: 'Откатить' };
    for (const [action, label] of Object.entries(labels)) {
      const target = changes.find(item => item.eligible_actions?.includes(action));
      if (!target) continue;
      const button = el('button', 'text-button', label);
      button.type = 'button';
      button.addEventListener('click', () => busy(button, () => reviewChange(target, action, listing)));
      actions.append(button);
    }
    if (actions.children.length) row.append(actions);
    return row;
  }

  async function loadMemoryChanges(message = '') {
    const { learnerId } = state;
    if (!learnerId || state.account?.role !== 'teacher' || state.memoryChanges?.reviewing) return;
    const listing = { revision: null };
    state.memoryChanges = listing;
    const root = $('#memory-changes-list'), status = $('#memory-changes-status');
    root.replaceChildren();
    status.textContent = `${message}Загрузка…`;
    try {
      const data = await request(`/learners/${encodeURIComponent(learnerId)}/memory-changes`);
      if (state.memoryChanges !== listing) return;
      listing.revision = data.revision;
      const groups = groupMemoryChanges(Array.isArray(data.items) ? data.items : []);
      root.replaceChildren(...groups.map(group => renderMemoryChange(group, listing)));
      status.textContent = message + (groups.length
        ? `Изменений: ${groups.length}. Ревизия списка: ${listing.revision ?? '–'}.`
        : 'Автоматических изменений пока нет.');
    } catch (error) {
      if (state.memoryChanges === listing) status.textContent = message + errorText(error);
    }
  }

  async function reviewChange(change, action, listing) {
    if (state.memoryChanges !== listing || listing.reviewing || !Number.isInteger(listing.revision)) return;
    const { learnerId } = state;
    const buttons = $$('#memory-changes-list button:not(:disabled)');
    buttons.forEach(button => { button.disabled = true; });
    listing.reviewing = true;
    let message = '';
    try {
      await request(`/learners/${encodeURIComponent(learnerId)}/memory-changes/review`, {
        method: 'POST', body: {
          expected_revision: listing.revision,
          actions: [{ id: change.candidate_id ?? change.change_id, action }],
          request_id: crypto.randomUUID(),
        },
      });
      if (state.memoryChanges === listing) toast('Решение записано.');
    } catch (error) {
      if (state.memoryChanges !== listing) return;
      if (error.status !== 409) throw error;
      message = 'Список изменился, обновите решение. ';
    } finally {
      listing.reviewing = false;
      buttons.forEach(button => { button.disabled = false; });
    }
    if (state.memoryChanges === listing) await loadMemoryChanges(message);
  }

  async function showLessonProcessing(sessionId) {
    const { learnerId } = state;
    const attempt = {};
    lessonProcessingRequest = attempt;
    const panel = $('#lesson-processing-panel');
    const status = $('#lesson-processing-status'), summaryText = $('#lesson-summary-text');
    const provenanceNote = $('#lesson-provenance'), changes = $('#lesson-processing-changes');
    status.textContent = 'Загрузка…';
    summaryText.textContent = provenanceNote.textContent = '';
    changes.replaceChildren();
    panel.hidden = false;
    panel.focus();
    let data;
    try {
      data = await request(`/learners/${encodeURIComponent(learnerId)}/learning-sessions/${encodeURIComponent(sessionId)}/processing-result`);
    } catch (error) {
      if (lessonProcessingRequest === attempt) status.textContent = errorText(error);
      return;
    }
    if (lessonProcessingRequest !== attempt) return;
    const statusText = { completed: 'Обработка завершена.', partial: 'Обработка завершена частично – часть материалов не учтена.', failed: 'Обработка не удалась. Сообщение сохранено, повторите обработку позже.', pending: 'Обработка ещё выполняется.', unavailable: 'Итоги занятия пока недоступны.' };
    status.textContent = statusText[data.status] || `Статус: ${data.status || '–'}`;
    const summary = data.summary || {};
    summaryText.textContent = summary.text || '(итогов пока нет)';
    const provenance = [];
    if (summary.source_refs?.length) provenance.push(`Источники итогов: ${summary.source_refs.length}.`);
    if (Array.isArray(summary.coverage?.omitted) && summary.coverage.omitted.length) provenance.push(`Пропущенные фрагменты: ${summary.coverage.omitted.length}.`);
    if (Array.isArray(data.warnings) && data.warnings.length) provenance.push(`Предупреждения: ${data.warnings.length}.`);
    provenanceNote.textContent = provenance.join(' ');
    for (const [kind, items] of [['personal_change', data.personal_changes], ['academic_candidate', data.academic_candidates]]) {
      changes.append(...(items || []).map(item => renderMemoryChange([{ ...item, kind }])));
    }
  }

  async function downloadLearnerHistory() {
    const { learnerId, viewRevision } = state;
    if (!learnerId || state.account?.role !== 'teacher') return;
    let blob;
    try {
      blob = await request(`/learners/${encodeURIComponent(learnerId)}/history/export?format=md`, { responseType: 'blob' });
    } catch (error) {
      if (viewRevision !== state.viewRevision) return;
      if (error.status !== 404) throw error;
      toast('Скачивание истории пока недоступно.');
      return;
    }
    if (viewRevision !== state.viewRevision) return;
    const link = el('a');
    const url = URL.createObjectURL(blob);
    link.href = url;
    link.download = `learner-history-${learnerId}.md`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 0);
  }

  async function refreshGuidedLessonState() {
    const learnerId = state.learnerId, session = state.learningSessionsByLearner.get(learnerId);
    const stateNode = $('#guided-lesson-state'), toggle = $('#guided-lesson-toggle');
    if (state.account?.role !== 'student' || !session) { toggle.hidden = true; stateNode.hidden = true; return; }
    try {
      const lessonState = await request(`/learners/${encodeURIComponent(learnerId)}/learning-sessions/${encodeURIComponent(session.learning_session_id)}/lesson-state`);
      toggle.hidden = !lessonState.lesson_id;
      if (lessonState.lesson_id) {
        $('#chat-guided-lesson').checked = true;
        stateNode.hidden = false;
        stateNode.textContent = `Подготовленный урок учителя. Этап: ${stageLabels[lessonState.stage] || lessonState.stage || '—'}.`;
      } else { stateNode.hidden = true; }
    } catch (error) {
      if (error.status === 503) { toggle.hidden = true; stateNode.hidden = true; }
      else if (error.status !== 404) { toggle.hidden = false; }
    }
  }

  $('#create-lesson').addEventListener('click', () => busy($('#create-lesson'), createFullLesson));
  $('#confirm-lesson').addEventListener('click', () => busy($('#confirm-lesson'), confirmLesson));
  $('#assign-lesson').addEventListener('click', () => busy($('#assign-lesson'), assignLesson));
  $('#refresh-memory-changes').addEventListener('click', () => busy($('#refresh-memory-changes'), loadMemoryChanges));
  $('#download-learner-history').addEventListener('click', () => busy($('#download-learner-history'), downloadLearnerHistory));
  $('#show-lesson-summary').addEventListener('click', () => busy($('#show-lesson-summary'), async () => {
    const session = state.learningSessionsByLearner.get(state.learnerId);
    if (!session?.learning_session_id) { toast('Сначала начните занятие.'); return; }
    await showLessonProcessing(session.learning_session_id);
  }));
  $('#chat-guided-lesson').addEventListener('change', () => { if (!$('#chat-guided-lesson').checked) $('#guided-lesson-state').hidden = true; });

  const assignmentStatusLabels = { pending: 'Новое задание – можно начать', started: 'Занятие начато – можно продолжить', completed: 'Задание завершено' };
  async function loadAssignments() {
    if (state.account?.role !== 'student' || !state.learnerId) { $('#assignments-panel').hidden = true; return; }
    const learnerId = state.learnerId, token = state.token, revision = state.viewRevision;
    $('#assignments-panel').hidden = false;
    $('#assignments-status').textContent = 'Загрузка…';
    try {
      const data = await request(`/learners/${encodeURIComponent(learnerId)}/lesson-assignments`);
      if (token !== state.token || revision !== state.viewRevision || learnerId !== state.learnerId) return;
      renderAssignments(Array.isArray(data.items) ? data.items : []);
    } catch (error) {
      if (token !== state.token || learnerId !== state.learnerId) return;
      if (error.status === 503) { $('#assignments-panel').hidden = true; return; }
      $('#assignments-status').textContent = `Не удалось загрузить задания. ${errorText(error)}`;
    }
  }
  function renderAssignments(items) {
    const list = $('#assignments-list'); list.replaceChildren();
    if (!items.length) { $('#assignments-status').textContent = 'Новых заданий пока нет. Начните обычную беседу или подождите учителя.'; return; }
    items.forEach(item => {
      const row = el('div', 'memory-change-item');
      row.append(el('strong', '', item.lesson_title || 'Подготовленный урок учителя'));
      row.append(el('p', '', assignmentStatusLabels[item.status] || `Статус: ${item.status || '—'}`));
      if (item.status !== 'completed') {
        const button = el('button', 'text-button', item.status === 'started' ? 'Продолжить занятие' : 'Начать занятие');
        button.addEventListener('click', () => busy(button, () => startAssignment(item)));
        row.append(button);
      }
      list.append(row);
    });
    $('#assignments-status').textContent = `Заданий: ${items.length}.`;
  }
  async function startAssignment(item) {
    const learnerId = state.learnerId;
    $('#assignments-status').textContent = 'Открываем занятие…';
    const data = await request(`/learners/${encodeURIComponent(learnerId)}/lesson-assignments/${encodeURIComponent(item.assignment_id)}/start`, { method: 'POST', body: { request_id: crypto.randomUUID() } });
    toast(data.status === 'started' ? 'Возвращаемся к занятию.' : 'Занятие началось.');
    // Provisional session so the restore below sees an active one; the server
    // response then replaces it with the persisted truth and messages.
    state.learningSessionsByLearner.set(learnerId, { learning_session_id: data.learning_session_id,
      topic_id: item.topic_id || data.topic_id || 'math', topic_title: item.lesson_title || 'Подготовленный урок',
      subject_id: 'math', status: 'active', session_mode: 'standard' });
    await restoreLearningSession();
    $('#chat-guided-lesson').checked = true;
    renderLearningSession();
    await refreshGuidedLessonState();
    await loadAssignments();
    return data;
  }
  boot();
})();
