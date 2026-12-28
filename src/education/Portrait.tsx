/* Small editorial illustrations for the three fictional investor profiles. */
function Teacher() {
  return <>
    <path fill="#30796c" d="M39 148q0-36 21-44l30-11h25l25 9q23 9 26 46z" />
    <path fill="#22594f" d="M37 148q6-32 29-36l9 36zm131 0q-6-31-26-38l-4 38z" />
    <path fill="#e1a27b" d="M86 69h29v33l-10 19-19-9z" />
    <path fill="#fff3db" d="m81 94 21 14 18-15 8 5-17 50H93L73 99z" />
    <path fill="#56998b" d="m72 96 10-7 19 59-30-30 8-6zm51-7-17 59 27-36-9-4 7-10z" />
    <path fill="#1e5148" d="m102 108-6 7 4 5-2 22 4 6 5-5-2-23 4-6z" />
    <path fill="#f0b78d" d="M67 53q2-32 34-31 33 0 34 34 10-3 6 9-2 8-8 7-7 22-30 24-25 0-34-23-9 2-10-12 0-7 8-8z" />
    <path fill="#647572" d="M67 68q-12-23-3-36 9-19 23-20 21-10 45 4-4 2-6 6 16 9 6 45l-5-9-4-22q-20 2-43-3l-6 21z" />
    <path fill="#dce2d5" d="M68 62q-7-16-6-27 5-12 14-15 12-16 36-11 17 1 24 12l-8 2q12 11 6 29l-6 7-6-26q-11 2-31-3l-15 3z" />
    <g stroke="#2b4d4b" fill="none" strokeWidth="2">
      <rect x="76" y="55" width="22" height="13" rx="5" /><rect x="107" y="55" width="22" height="13" rx="5" />
      <path d="M98 59h9M77 57l-8-4m60 4 5-5" />
    </g>
    <path d="M86 60v2m32-2v2" stroke="#273e3c" strokeWidth="3" strokeLinecap="round" />
    <path d="M103 61l-2 8 4 1m-10 8q8 6 17 0" fill="none" stroke="#955c49" strokeWidth="1.6" strokeLinecap="round"/>
    <path d="M77 50q10-4 17 0m16 0q7-4 17 0" stroke="#8d8f80" strokeWidth="3" fill="none"/>
  </>
}

function Engineer() {
  return <>
    <path fill="#254958" d="M39 148q3-32 23-42l29-10 20-1 28 10q23 8 27 43z"/>
    <path fill="#173946" d="M54 148l8-26 8 26zm96 0-6-21-6 21z"/>
    <path fill="#f7e9d0" d="m80 97 22 16 19-16 8 6-14 45H92l-16-45z"/>
    <path fill="#c68863" d="M87 78h29l1 27q-15 17-31 1z"/>
    <path fill="#3b6972" d="m87 94-18 8-1 13 12 2-3 7 19 24zm30 0 16 9 4 10-13 5 5 6-21 24z"/>
    <path fill="#e9a979" d="M70 56q1-32 32-32 31 0 31 31 14-2 7 12-2 5-8 5-9 25-31 26-23-2-30-25-10 0-11-12-1-9 10-5z"/>
    <path fill="#1b3438" d="M68 64Q54 39 61 26l7 2Q70 7 97 9l-4-6q28 0 33 13 15-1 14 19l6-3q-2 14-11 24l-4 8-6-21-10-9q-12 11-30 11l5-6-14 6-4 18z"/>
    <path fill="#2c4c50" d="M64 36q18-25 49-19-16 0-33 17l8-11z"/>
    <path d="M79 54q9-4 15-1m15 0q7-3 15 1m-36 7v2m28-2v2" stroke="#1e393d" strokeWidth="3" strokeLinecap="round" fill="none" />
    <path d="M101 61l-2 9 4 1m-11 7q12 7 21-1" fill="none" stroke="#964e3e" strokeWidth="1.7" strokeLinecap="round"/>
  </>
}

function Partner() {
  return <>
    <path fill="#3d3938" d="M58 117q8-30 6-58-3-43 39-44 37-1 38 46 1 33 9 48-34 19-92 8z"/>
    <path fill="#ca784e" d="M42 148q2-36 42-49l34-1q36 10 42 50z"/>
    <path fill="#ab5c40" d="m60 148 3-19 8 19zm82 0-6-18-6 18z"/>
    <path fill="#d89873" d="M88 81h26l3 25-15 22-16-21z"/>
    <path fill="#fbe5bd" d="m86 96 16 21 15-22 9 8-9 28-15-11-12 11-13-27z"/>
    <path fill="#efb68d" d="M72 59q0-31 28-31 32 0 32 32 11-2 7 8-2 6-8 5-6 22-30 24-22-3-28-24-12-2-9-12 1-5 8-2z"/>
    <path fill="#413d3c" d="M71 69q-7-17 4-39 7-12 27-12 28-1 33 31l-3 16q-15-8-19-28-11 18-42 21z"/>
    <path d="M80 57q7-3 12-1m19 0q7-2 12 2m-35 5v1m28-1v1" stroke="#483736" strokeWidth="2.7" strokeLinecap="round" fill="none" />
    <path d="M101 64l-2 7 3 1m-8 7q8 5 16 0" stroke="#b45f52" strokeWidth="1.8" fill="none" strokeLinecap="round"/>
    <g fill="#ffe6ac"><circle cx="70" cy="75" r="2.6"/><circle cx="133" cy="75" r="2.6"/><circle cx="102" cy="134" r="2"/></g>
  </>
}

export default function Portrait({ roleId }: { roleId: string }) {
  return (
    <svg aria-hidden="true" viewBox="0 0 200 148" className="edu-portrait">
      <circle cx="102" cy="88" r="72" fill="var(--halo)" />
      <circle cx="102" cy="88" r="79" fill="none" stroke="var(--halo)" strokeWidth="1.2" />
      {roleId === 'cautious' ? <Teacher /> : roleId === 'growth' ? <Engineer /> : <>
        <g transform="translate(-12 1) scale(.995)"><Engineer /></g>
        <g transform="translate(70 32) scale(.8)"><Partner /></g>
      </>}
    </svg>
  )
}
