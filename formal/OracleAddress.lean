import ExpansionMasks

/-! One finite address space for all bit strings shorter than 2^128 bits.
Transcript framing is byte-aligned, including the fixed indexed initialization. -/

namespace OracleAddress
open HashDependencies ExpansionMasks TranscriptHistory
open CheckpointCovers Cslib.Crypto.QROM Cslib.Quantum
open scoped BigOperators
noncomputable section

set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

abbrev Address := { l : List Bool // l.length < 2^128 }

private def coords (a : Address) : Σ n : Fin (2^128), Fin n.val → Bool :=
  ⟨⟨a.val.length, a.property⟩, a.val.get⟩

instance : Fintype Address := Fintype.ofInjective coords (by
  intro a b eq
  have h := congrArg (fun u => List.ofFn u.2) eq
  change List.ofFn a.val.get = List.ofFn b.val.get at h
  rw [List.ofFn_get, List.ofFn_get] at h
  exact Subtype.ext h)

def wire (a : Address) := a.val
theorem faithful : Function.Injective wire := fun _ _ h => Subtype.ext h

theorem length (a : Event) :
    a.wire.length = 768 + a.tag.length + a.label.length + a.data.length := by
  simp only [Event.wire, List.length_append, List.length_ofFn, sized, u64, List.length_nil]
  omega

theorem fits (a : Event) (ok : a.valid) : a.wire.length < 2^128 := by
  obtain ⟨_,⟨ta,tb⟩,⟨la,lb⟩,⟨da,db⟩⟩ := ok
  rw [length]
  omega

def frame (a : Event) (ok : a.valid) : Address := ⟨a.wire, fits a ok⟩

def codec : Codec Address where
  wire := wire
  addr k i h := frame (event k i h) (ExpansionMasks.valid _ _ _)
  frame _ _ _ _ := rfl

def start :=
  let domain := octets ("OBORO-public-bf16-indexed-diagonals-v1".toList.map Char.toNat)
  octets ("OBORO-TRANSCRIPT512-V2:".toList.map Char.toNat) ++ sized domain []

theorem start_size : start.length = 552 := by decide +kernel

def initial : Address := ⟨start, by rw [start_size]; decide⟩

def first (a : Address) : Bool := decide (a = initial)

theorem exact_first (a : Address) : first a = true ↔ a = initial := decide_eq_true_iff

theorem later (a : Event) : start ≠ a.wire := by
  intro eq
  have e := congrArg List.length eq
  rw [start_size, length] at e
  omega

theorem disjoint : ¬ exposed codec initial := by
  rintro ⟨k,i,v,bound,h⟩
  exact later (event k i v) ((congrArg codec.wire h).symm.trans (codec.frame _ _ bound _))

theorem linked (a : Event) (ok : a.valid) (t : Address → Digest) :
    (scheme codec t).previous (frame a ok) = a.previous :=
  TranscriptHistory.previous a

theorem signal_valid (k : Key) (m : Fin 4) (v : Digest) : (announce k m v).valid := by
  refine ⟨k.val.1.isLt, ?_, (ExpansionMasks.valid k 0 v).2.2.1, ?_⟩
  · change Valid (octets ("pcs-queries".toList.map Char.toNat))
    unfold Valid
    decide +kernel
  · simp [Valid,announce,u64]

theorem unchanged (x : Address) (t : Address → Digest) (v : Digest)
    (none : ∀ k, ¬ signal codec x k) : (scheme codec t).chain x v = v := by
  have empty : classify codec x = Option.none := by
    unfold classify
    rw [dite_eq_right (not_exists.mpr none)]
  have h : ∀ seed : Address → Option Key, seed x = Option.none →
      (layout codec t seed).chain x v = v := by
    intro seed value
    change ExpansionMasks.expand codec t seed x v = _
    rw [ExpansionMasks.expand, value]
  exact h _ empty

theorem root (t : Address → Digest) (v : Digest) : (scheme codec t).chain initial v = v := by
  refine unchanged _ _ _ ?_
  rintro k ⟨m,y,_,eq⟩
  exact later _ eq

/-- All other transcript events stay ordinary and have identity chain output. -/
theorem ordinary_frame (a : Event) (ok : a.valid)
    (i : a.tag ≠ octets ("indices".toList.map Char.toNat))
    (p : a.tag ≠ octets ("pcs-queries".toList.map Char.toNat))
    (t : Address → Digest) (v : Digest) :
    ¬ exposed codec (frame a ok) ∧ (scheme codec t).chain (frame a ok) v = v := by
  constructor
  · rintro ⟨k,j,y,lt,eq⟩
    have e : a.wire = (event k j y).wire :=
      (congrArg codec.wire eq).symm.trans (codec.frame _ _ lt _)
    exact i (congrArg Event.tag (TranscriptHistory.injective ok (ExpansionMasks.valid _ _ _) e))
  · refine unchanged _ _ _ ?_
    rintro k ⟨m,y,_,eq⟩
    exact p (congrArg Event.tag (TranscriptHistory.injective ok (signal_valid k m y) eq))

theorem query (k : Key) (m : Fin 4) (prev : Digest) (ok : publicKey k m)
    (t : Address → Digest) (v : Digest) :
    let a := frame (announce k m prev) (signal_valid k m prev)
    ¬ exposed codec a ∧ (scheme codec t).chain a v =
      ExpansionMasks.endpoint (codec.addr k) t (blocks k) v := by
  have h : signal codec (frame (announce k m prev) (signal_valid k m prev)) k :=
    ⟨m, prev, ok, rfl⟩
  exact ⟨ordinary h, chained (t := t) h v⟩

/-- Chronological ordinary records. The seed occupies one record but
advances the counter across all the table calls. -/
inductive Chain (t : Address → Digest) (db : TranscriptHistory.Log Address) :
    ℕ → Digest → TranscriptHistory.Log Address → Prop where
  | start {v} : (initial,v) ∈ db → Chain t db 0 v [(initial,v)]
  | step {n prev h} (past : Chain t db n prev h)
      (a : Event) (ok : a.valid) (counter : a.seq = n+1)
      (link : a.previous = prev)
      (i : a.tag ≠ octets ("indices".toList.map Char.toNat))
      (p : a.tag ≠ octets ("pcs-queries".toList.map Char.toNat))
      (v : Digest) (known : (frame a ok,v) ∈ db) :
      Chain t db (n+1) v (h ++ [(frame a ok,v)])
  | query {n prev h} (past : Chain t db n prev h)
      (k : Key) (m : Fin 4) (ok : publicKey k m) (counter : k.val.1.val = n+1)
      (v : Digest) (known : (frame (announce k m prev) (signal_valid k m prev),v) ∈ db) :
      Chain t db (k.val.1.val + blocks k) (ExpansionMasks.endpoint (codec.addr k) t (blocks k) v)
        (h ++ [(frame (announce k m prev) (signal_valid k m prev),v)])


variable {t : Address → Digest} {db h : TranscriptHistory.Log Address}
    {n : ℕ} {prev : Digest}

theorem budget (history : Chain t db n prev h) : h.length ≤ n+1 ∧ n < 2^64 := by
  induction history with
  | start => exact ⟨le_rfl, by decide⟩
  | @step n prev h past a ok count _ _ _ _ _ ih =>
    rw [List.length_append, ← count]
    have := ok.1
    simp only [List.length_singleton]
    omega
  | @query n prev h past k _ _ count _ _ ih =>
    rw [List.length_append]
    simp only [List.length_singleton]
    exact ⟨by omega, k.property⟩

theorem not_first (a : Event) (ok : a.valid) : first (frame a ok) = false := by
  rw [first, decide_eq_false_iff_not]
  intro eq
  exact later a (congrArg wire eq.symm)

theorem path (history : Chain t db n prev h)
    (x : Address) (link : (scheme codec t).previous x = prev) :
    Prefix (scheme codec t) first db x h := by
  induction history generalizing x with
  | start known =>
    exact .first known ((root _ _).trans link.symm) ((exact_first _).mpr rfl)
  | step past a ok _ eq i p v known ih =>
    exact .more known ((ordinary_frame a ok i p t v).2.trans link.symm)
      (not_first a ok) (ih _ ((linked a ok t).trans eq))
  | @query n prev h past k m ok counter v known ih =>
    exact .more known ((query k m prev ok t v).2.trans link.symm)
      (not_first _ (signal_valid k m prev)) (ih _ (linked _ (signal_valid k m prev) t))

/-- The scan is bounded even when the candidate address has no committed
answer yet. All earlier records lie in its reachable slice. -/
theorem recover {P : Type} (history : Chain t db n prev h)
    (a : Event) (ok : a.valid) (eq : a.previous = prev)
    {inspect : TranscriptHistory.Log Address → Decoder Address Digest P} {v : P}
    (seen : Runs (scheme codec t) (slice (scheme codec t) db (frame a ok)) (inspect h) v) :
    Runs (scheme codec t) (slice (scheme codec t) db (frame a ok))
      (backward (scheme codec t) first inspect (2^64) (frame a ok) []) v := by
  have prefixPath := path history _ ((linked a ok t).trans eq)
  refine TranscriptHistory.recover prefixPath ((budget history).1.trans (budget history).2)
    (TranscriptHistory.visible prefixPath) ?_
  simpa only [List.append_nil] using seen

abbrev Grammar (t : Address → Digest) :=
  Fin 336 → Address → TranscriptHistory.Log Address → Decoder Address Digest (Probe (scheme codec t))

def parser (g : Grammar t) : Parser (scheme codec t) :=
  fun i x => backward (scheme codec t) first (g i x) (2^64) x []

theorem recorded {g : Grammar t} (history : Chain t db n prev h)
    (a : Event) (ok : a.valid) (eq : a.previous = prev)
    {i : Fin 336} {p : Probe (scheme codec t)} {v : Digest} (mem : (frame a ok,v) ∈ db)
    (seen : Runs (scheme codec t) (slice (scheme codec t) db (frame a ok)) (g i (frame a ok) h) p)
    (localTest : p.test db v → p.test (slice (scheme codec t) db (frame a ok)) v) :
    Recorded (parser g) db p v :=
  ⟨_,i,mem,recover history a ok eq seen,localTest⟩

theorem parsed {g : Grammar t} {x : Address} {i : Fin 336} {p : Probe (scheme codec t)}
    (run : Runs (scheme codec t) db (parser g i x) p) :
    ∃ history, Prefix (scheme codec t) first db x history ∧ history.length ≤ 2^64 ∧
      Runs (scheme codec t) db (g i x history) p := by
  obtain ⟨history,order,size,run⟩ := TranscriptHistory.resolved run
  exact ⟨history,order,size,by simpa only [List.append_nil] using run⟩

variable {W : Type} [Fintype W]

open Classical in
def retained (saved : Expose.Log Address W) (j : Fin Calls) (a : Address × Digest × W) :=
  List.ofFn fun i => Expose.trimmed (exposed codec) saved j i a

omit [Fintype W] in
/-- All ordinary records survive trimming of the table calls. -/
theorem keep (saved : Expose.Log Address W) (j : Fin Calls) (a : Address × Digest × W)
    {x : Address} {v : Digest} (ordinary : ¬ exposed codec x)
    (mem : (x,v) ∈ List.ofFn fun i => saved i a) :
    (x,v) ∈ retained saved j a := by
  obtain ⟨i,hi⟩ := List.mem_ofFn.mp mem
  refine List.mem_ofFn.mpr ⟨i,?_⟩
  rw [Expose.trimmed,hi,ite_eq_right ordinary]

open Classical in
/-- Each prefix obligation starts at the end of the deterministic backward
walk. The grammar must justify the probe even on adversarial prefixes. -/
theorem joint (B : Expose.Trial Address W) (saved : Expose.Log Address W)
    (j : Fin Calls) (win : Address × Digest × W → Prop)
    (init : ‖B.init‖ ≤ 1) (auth : Authentic B Calls saved)
    (startRecorded : ∀ h a, (B.runAt addStep h Calls).ofLp a ≠ 0 → (saved j a).1 = initial)
    (interpret : ∀ t, GoodTable codec t → ∃ g : Grammar t,
      (∀ (D : OracleDB Address Digest) (x : Address), D x = none →
       ¬ (scheme codec t).Bad (mark (scheme codec t) (program (parser g))) (entries D) →
       ∀ i history p, Prefix (scheme codec t) first (slice (scheme codec t) (entries D) x) x history →
         Runs (scheme codec t) (slice (scheme codec t) (entries D) x) (g i x history) p →
         Replay (parser g) (entries D) (p.pre (entries D))) ∧
      ∀ h a, (B.runAt addStep (Expose.patch (exposed codec) t h) Calls).ofLp a ≠ 0 →
       win a → ¬ Expose.collision saved a →
       (scheme codec t).Collides (retained saved j a) ∨
         Replay (parser g) (retained saved j a) False) :
    (𝔼 h : Address → Digest, Expose.chance B win h) < 1 / 2^179 := by
  refine ExpansionMasks.joint (c := codec) B saved j win init auth ?_ ?_
  · intro h a ha
    rw [startRecorded h a ha]
    exact disjoint
  intro t good
  obtain ⟨g,before,after⟩ := interpret t good
  refine ⟨parser g, ?_, after⟩
  intro D x empty clear i p run
  obtain ⟨h,prefixOk,_,read⟩ := parsed run
  exact before D x empty clear i h p prefixOk read

end
end OracleAddress
