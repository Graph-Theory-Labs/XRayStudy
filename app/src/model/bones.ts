const ORDINAL = ['', '1st', '2nd', '3rd', '4th', '5th']
const SEGMENT = ['', 'proximal', 'middle', 'distal']

export const BONE_GROUPS: { label: string; bones: string[] }[] = [
  { label: 'Leg', bones: ['tibia', 'fibula'] },
  { label: 'Hindfoot', bones: ['talus', 'calcaneus'] },
  { label: 'Midfoot', bones: ['navicular', 'cuboid', 'cuneiform_medial', 'cuneiform_intermediate', 'cuneiform_lateral'] },
  { label: 'Metatarsals', bones: ['mt1', 'mt2', 'mt3', 'mt4', 'mt5'] },
  {
    label: 'Toes',
    bones: [
      'phalanx_1_1',
      'phalanx_1_2',
      ...[2, 3, 4, 5].flatMap((t) => [1, 2, 3].map((s) => `phalanx_${t}_${s}`)),
    ],
  },
]

const NAMES: Record<string, string> = {
  tibia: 'Tibia (shin bone)',
  fibula: 'Fibula',
  talus: 'Talus (ankle bone)',
  calcaneus: 'Calcaneus (heel bone)',
  navicular: 'Navicular',
  cuboid: 'Cuboid',
  cuneiform_medial: 'Medial cuneiform',
  cuneiform_intermediate: 'Intermediate cuneiform',
  cuneiform_lateral: 'Lateral cuneiform',
}

export function boneLabel(key: string): string {
  if (NAMES[key]) return NAMES[key]
  const mt = key.match(/^mt(\d)$/)
  if (mt) return `${ORDINAL[+mt[1]]} metatarsal`
  const ph = key.match(/^phalanx_(\d)_(\d)$/)
  if (ph) {
    const toe = +ph[1] === 1 ? 'Big toe' : `${ORDINAL[+ph[1]]} toe`
    // The big toe has no middle phalanx: its second bone is the distal one.
    const seg = +ph[1] === 1 && +ph[2] === 2 ? 'distal' : SEGMENT[+ph[2]]
    return `${toe}, ${seg} phalanx`
  }
  return key
}

export function shortLabel(key: string): string {
  return boneLabel(key).replace(/ \(.*\)$/, '').replace(' phalanx', '')
}
