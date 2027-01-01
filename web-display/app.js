(() => {
  const params = new URLSearchParams(window.location.search);
  const explicitWs = params.get('ws');

  function defaultWsUrl() {
    if (!explicitWs && location.host && location.protocol !== 'file:') {
      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      return `${proto}//${location.host}/ws`;
    }
    return explicitWs || `ws://${window.location.hostname || '127.0.0.1'}:8765`;
  }

  const wsUrl = defaultWsUrl();
  const state = {
    fontSize: 48,
    theme: 'dark',
    paused: false,
    autoScrollPaused: false,
    speakers: [
      { id: 'grandpa', name: '爷爷', color_key: 'grandpa', is_frozen: true },
      { id: 'mom', name: '妈妈', color_key: 'spk1', is_frozen: false },
      { id: 'son', name: '小明', color_key: 'spk2', is_frozen: false },
      { id: 'daughter', name: '小红', color_key: 'spk3', is_frozen: false },
      { id: 'guest', name: '家人', color_key: 'spk4', is_frozen: false },
    ],
    turns: new Map(),
    ws: null,
  };

  const elStream = document.getElementById('captionStream');
  const elScroll = document.getElementById('captionScroll');
  const elBottom = document.getElementById('bottomAnchor');
  const elStatusText = document.getElementById('statusText');
  const elStatusDot = document.getElementById('statusDot');
  const elFontSizeLabel = document.getElementById('fontSizeLabel');
  const elJumpLatest = document.getElementById('btnJumpLatest');
  const elModal = document.getElementById('reassignModal');
  const elModalPreview = document.getElementById('modalPreview');
  const elSpeakerChoices = document.getElementById('speakerChoices');
  const elEmpty = document.getElementById('emptyState');

  function setStatus(text) {
    elStatusText.textContent = text;
  }

  function applyFontSize(pt) {
    state.fontSize = Math.max(28, Math.min(72, pt));
    document.documentElement.style.setProperty('--caption-size', `${state.fontSize}px`);
    elFontSizeLabel.textContent = `${state.fontSize} pt`;
  }

  function applyTheme(theme) {
    state.theme = theme;
    document.documentElement.setAttribute('data-theme', theme);
    document.getElementById('btnTheme').textContent = theme === 'dark' ? '浅色' : '深色';
  }

  function renderTurn(turn) {
    elEmpty.classList.add('hidden');
    let row = document.querySelector(`.turn-row[data-turn-id="${turn.turn_id}"]`);
    if (!row) {
      row = document.createElement('article');
      row.className = 'turn-row';
      row.dataset.turnId = turn.turn_id;

      const badge = document.createElement('button');
      badge.type = 'button';
      badge.className = 'speaker-badge';
      badge.addEventListener('click', () => openReassignModal(turn.turn_id));

      const body = document.createElement('p');
      body.className = 'turn-body';
      const committed = document.createElement('span');
      committed.className = 'committed-text';
      const tentative = document.createElement('span');
      tentative.className = 'tentative-text';
      body.append(committed, tentative);

      const overlap = document.createElement('span');
      overlap.className = 'overlap-badge';

      row.append(badge, body, overlap);
      elStream.appendChild(row);
    }

    row.dataset.color = turn.color_key || 'grandpa';
    const badge = row.querySelector('.speaker-badge');
    badge.textContent = turn.speaker_name;
    badge.setAttribute('aria-label', `说话人 ${turn.speaker_name}，点按改正`);
    row.querySelector('.committed-text').textContent = turn.committed_text || '';
    row.querySelector('.tentative-text').textContent = turn.tentative_text || '';
    const overlapEl = row.querySelector('.overlap-badge');
    overlapEl.textContent = turn.is_overlap ? '同时说话' : '';
    overlapEl.classList.toggle('hidden', !turn.is_overlap);

    if (!state.autoScrollPaused) {
      elBottom.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }
  }

  function openReassignModal(turnId) {
    const turn = state.turns.get(turnId);
    if (!turn) return;
    elModalPreview.textContent = `${turn.committed_text || ''}${turn.tentative_text || ''}`;
    elSpeakerChoices.innerHTML = '';
    for (const spk of state.speakers) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'speaker-choice-btn';
      btn.dataset.speakerId = spk.id;
      const left = document.createElement('span');
      left.className = 'choice-left';
      const swatch = document.createElement('span');
      swatch.className = 'choice-swatch';
      swatch.style.background = `var(--spk-${spk.color_key})`;
      const label = document.createElement('span');
      label.textContent = spk.name;
      left.append(swatch, label);
      btn.appendChild(left);
      if (spk.is_frozen) {
        const tag = document.createElement('span');
        tag.className = 'choice-tag';
        tag.textContent = '固定';
        btn.appendChild(tag);
      }
      btn.addEventListener('click', () => {
        if (state.ws && state.ws.readyState === WebSocket.OPEN) {
          state.ws.send(JSON.stringify({
            type: 'reassign_speaker',
            turn_id: turnId,
            new_speaker_id: spk.id,
          }));
        } else {
          turn.speaker_id = spk.id;
          turn.speaker_name = spk.name;
          turn.color_key = spk.color_key;
          turn.is_overlap = false;
          renderTurn(turn);
        }
        elModal.classList.add('hidden');
      });
      elSpeakerChoices.appendChild(btn);
    }
    elModal.classList.remove('hidden');
  }

  function handleMessage(evt) {
    if (evt.type === 'hello') {
      if (Array.isArray(evt.speakers) && evt.speakers.length > 0) state.speakers = evt.speakers;
      if (!state.paused) setStatus('正在听');
      const detail = [evt.device_name, evt.engine].filter(Boolean).join(' · ');
      elStatusText.title = detail;
      return;
    }
    if (evt.type === 'session_control') {
      if (typeof evt.action === 'string' && evt.action.startsWith('pace ')) return;
      state.paused = evt.action === 'pause';
      document.getElementById('btnPause').textContent = state.paused ? '继续' : '暂停';
      elStatusDot.classList.toggle('paused', state.paused);
      setStatus(state.paused ? '已暂停' : '正在听');
      return;
    }
    if (evt.type === 'caption_upsert') {
      if (state.paused) return;
      if (evt.is_final && !evt.committed_text && !evt.tentative_text) {
        const existing = state.turns.get(evt.turn_id);
        if (existing && existing.tentative_text && existing.tentative_text !== '…') {
          existing.committed_text = existing.tentative_text;
          existing.tentative_text = '';
          existing.is_final = true;
          renderTurn(existing);
        } else {
          state.turns.delete(evt.turn_id);
          const stale = document.querySelector(`.turn-row[data-turn-id="${evt.turn_id}"]`);
          if (stale) stale.remove();
        }
        return;
      }
      state.turns.set(evt.turn_id, evt);
      renderTurn(evt);
      if (state.turns.size > 300) {
        const oldestKey = state.turns.keys().next().value;
        state.turns.delete(oldestKey);
        const oldestRow = document.querySelector(`.turn-row[data-turn-id="${oldestKey}"]`);
        if (oldestRow) oldestRow.remove();
      }
    }
  }

  function connectWebSocket() {
    try {
      const ws = new WebSocket(wsUrl);
      state.ws = ws;
      ws.addEventListener('open', () => {
        if (!state.paused) setStatus('正在听');
      });
      ws.addEventListener('message', (msg) => {
        try { handleMessage(JSON.parse(msg.data)); } catch (_) {}
      });
      ws.addEventListener('close', () => {
        if (!state.paused) setStatus('正在重新连接');
        setTimeout(connectWebSocket, 800);
      });
    } catch (_) {
      setStatus('连接失败');
    }
  }

  document.getElementById('btnFontDown').addEventListener('click', () => applyFontSize(state.fontSize - 4));
  document.getElementById('btnFontUp').addEventListener('click', () => applyFontSize(state.fontSize + 4));
  document.getElementById('btnTheme').addEventListener('click', () => {
    applyTheme(state.theme === 'dark' ? 'light' : 'dark');
  });
  document.getElementById('btnPause').addEventListener('click', () => {
    state.paused = !state.paused;
    document.getElementById('btnPause').textContent = state.paused ? '继续' : '暂停';
    elStatusDot.classList.toggle('paused', state.paused);
    setStatus(state.paused ? '已暂停' : '正在听');
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({
        type: 'session_control',
        action: state.paused ? 'pause' : 'resume',
      }));
    }
  });
  document.getElementById('btnFullscreen').addEventListener('click', () => {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
    else document.exitFullscreen?.();
  });
  document.getElementById('btnCloseModal').addEventListener('click', () => {
    elModal.classList.add('hidden');
  });

  elScroll.addEventListener('scroll', () => {
    const distance = elScroll.scrollHeight - elScroll.scrollTop - elScroll.clientHeight;
    state.autoScrollPaused = distance > 120;
    elJumpLatest.classList.toggle('hidden', !state.autoScrollPaused);
  });
  elJumpLatest.addEventListener('click', () => {
    state.autoScrollPaused = false;
    elJumpLatest.classList.add('hidden');
    elBottom.scrollIntoView({ behavior: 'smooth', block: 'end' });
  });

  applyFontSize(48);
  applyTheme('dark');
  connectWebSocket();
})();
