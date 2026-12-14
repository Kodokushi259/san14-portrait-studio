export const state = {
  lang: "zh-Hans",
  settings: {},
  version: {},
  models: [],
  poseModels: [],
  sessions: [],
  selectedSid: null,
  activeTab: "preview",
  runningBatch: false,
  batchTargets: null,
  preview512Rgb: false,
  preview2048Rgb: false,
  preview2048Sim: false,
};

// 记录近期已删除/清空的会话 sid，拦住晚到的 SSE 事件避免幽灵图复活
export const deletedSids = new Set();

export function markDeletedSids(sids) {
  for (const sid of sids) {
    if (sid) deletedSids.add(sid);
  }
}

export function unmarkDeletedSids(sids) {
  for (const sid of sids) {
    if (sid) deletedSids.delete(sid);
  }
}

export function getSelectedSession() {
  return state.sessions.find((s) => s.sid === state.selectedSid) || null;
}

export function upsertSession(sess) {
  if (!sess || !sess.sid || deletedSids.has(sess.sid)) return;
  const idx = state.sessions.findIndex((s) => s.sid === sess.sid);
  if (idx >= 0) {
    state.sessions[idx] = sess;
  } else {
    state.sessions.push(sess);
  }
}
