import type { AskStep } from '../aiApi'

export const ID_PATTERN = /(ARG-[2-9A-HJ-NP-Z]{4}-[2-9A-HJ-NP-Z]{6})/

const TOOL_TEXT: Record<string, (a: Record<string, string>) => string> = {
  list_videos: () => 'Listed every video',
  open_video: (a) => `Opened ${a.video} in the Workspace`,
  set_speed: (a) => `Set ${a.video} to ${a.speed}x speed`,
  play_video: (a) => ((a.state ?? '').toLowerCase().includes('pause') ? `Paused ${a.video}` : `Played ${a.video}`),
  video_people: (a) => `Listed the people in ${a.video}`,
  get_identity: (a) => `Matched ${a.video} ${a.person} against saved IDs`,
  search_everywhere: (a) => `Searched every upload for ${a.video} ${a.person}`,
  compare_people: (a) => `Compared ${a.video_a} ${a.person_a} with ${a.video_b} ${a.person_b}`,
  get_iris_quality: (a) => `Checked the irises of ${a.video} ${a.person}`,
  look_at_eye: (a) => `Looked at the ${a.side} eye of ${a.video} ${a.person}`,
  find_id: (a) => `Looked up ${a.subject}`,
  summarize_video: (a) => `Read the timeline of ${a.video}`,
  look_at_frame: (a) => `Looked at ${a.video} at ${a.time}`,
  show_frame: (a) => `Showed the frame of ${a.video} at ${a.time}`,
  zoom_box: () => 'Zoomed into the box you drew and checked the eye',
  take_picture: (a) => `Took a picture of ${a.video} ${a.person} at ${a.time} and checked the eye`,
  jump_to: (a) => `Moved the video to ${a.time}${a.person && a.person !== 'none' ? ` and selected ${a.person}` : ''}`,
  follow_person: (a) => (['all', 'everyone'].includes((a.person ?? '').toLowerCase()) ? 'Showed everyone again' : `Followed ${a.person} in ${a.video}`),
}

/** Plain words for one tool the assistant ran. */
export function stepText(step: AskStep): string {
  const text = TOOL_TEXT[step.tool]?.(step.args ?? {}) ?? step.tool
  return step.error ? `${text}: ${step.error}` : text
}

/** Splits an answer into plain text and saved IDs, so IDs can show as chips. */
export function splitIds(text: string): { text: string; id: boolean }[] {
  return text.split(ID_PATTERN).filter(Boolean).map((part) => ({ text: part, id: ID_PATTERN.test(part) }))
}