import ChallengeFrames

/-! Successful byte draws, including retries, give the exact field
parser trace used by the recorded checkpoint argument. -/
namespace ChallengeReplay
open FieldPrefix (Digest)
open ChallengeFrames (name digest read)
open WireOctets (view)
open FieldStream (Block Tape store)
open FieldDraw (Phase)
open M31Tower (E16 p)
open CheckpointCovers
open OracleAddress (Address)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def key (b : ByteArray) : Address :=
  if h : (view b).length < 2^128 then ⟨view b,h⟩ else ⟨[],by decide⟩

def fits (l : Tape) := ∀ t ∈ l, t.1.size < 2^64

def log (l : Tape) : TranscriptHistory.Log Address :=
  l.map fun (x,y) => (key x,digest y)

def result (r : FieldStream.Result) : Option (FieldDraw.Result Address) :=
  (read r.1).map fun z => (z,digest r.2.1,r.2.2.1,log r.2.2.2)

theorem at_key {b : ByteArray} (room : b.size < 2^64) : OracleAddress.wire (key b) = view b := by
  have small : (view b).length < 2^128 := by rw [WireOctets.size]; omega
  rw [key,dite_eq_left small]
  rfl

theorem kept (y : Block) {z : ℕ} (h : z ∈ (FieldStream.words y).filterMap FieldStream.candidate) :
    z < p := by
  obtain ⟨w,_,ok⟩ := List.mem_filterMap.mp h
  simp only [ChallengeFrames.keep,FieldDraw.keep] at ok
  split at ok
  next h => rwa [← Option.some.inj ok]
  next => contradiction

theorem next_words {pending : List ℕ} (valid : ∀ a ∈ pending, a < p)
    (y : Block) : ∀ a ∈ pending ++ (FieldStream.words y).filterMap FieldStream.candidate, a < p := by
  intro a ha
  exact (List.mem_append.mp ha).elim (valid a) (kept y)

theorem parser (phase : Phase) (label : ByteArray) (prev : Block) (seq : ℕ)
    (pending : List ℕ) (short : pending.length < 16) (valid : ∀ a ∈ pending, a < p)
    (l : Tape) (room : fits l) :
    FieldDraw.consume OracleAddress.wire phase (view label) (digest prev) seq pending (log l) =
      (FieldStream.sample (name phase) label prev seq (store pending) l).bind result := by
  induction l generalizing prev seq pending with
  | nil => rfl
  | cons pair tail ih =>
    obtain ⟨x,y⟩ := pair
    have hi : x.size < 2^64 := room (x,y) (by simp)
    have rest : fits tail := fun t h => room t (List.mem_cons_of_mem _ h)
    have eq : log ((x,y)::tail) = (key x,digest y)::log tail := rfl
    rw [eq,FieldDraw.consume,FieldStream.sample,at_key hi]
    simp only [← ChallengeFrames.match_frame]
    by_cases h : seq+1 < 2^64 ∧ x = FieldStream.frame (name phase) label prev seq
    · rw [ite_eq_left h,ite_eq_left h]
      simp only [FieldStream.fill_eq short,FieldStream.store_size,
        ← ChallengeFrames.words,← ChallengeFrames.keep]
      let xs := pending ++ (FieldStream.words y).filterMap FieldStream.candidate
      by_cases small : xs.length < 16
      · have take : xs.take 16 = xs := List.take_of_length_le small.le
        have len : 4*(xs.take 16).length < 64 := by rw [take]; omega
        rw [ite_eq_left small,ite_eq_left len,take]
        exact ih y (seq+1) xs small (next_words valid y) rest
      · have len : (xs.take 16).length = 16 := by rw [List.length_take];omega
        have good : FieldDraw.Canonical (xs.take 16) :=
          ⟨len,fun a ha => next_words valid y a (List.mem_of_mem_take ha)⟩
        have no : ¬ 4*(xs.take 16).length < 64 := by omega
        rw [ite_eq_right small,ite_eq_right no,Option.bind_some,result]
        exact congrArg (Option.map (fun z => (z,digest y,seq+1,log tail)))
          (ChallengeFrames.stored good).symm
    · simp only [h,↓reduceIte,Option.bind_none]

theorem emitted (domain label : ByteArray) (prev : Block) (seq : ℕ)
    (pending : List ℕ) (short : pending.length < 16) (valid : ∀ a ∈ pending, a < p)
    (l : Tape) {out : FieldStream.Result}
    (ok : FieldStream.sample domain label prev seq (store pending) l = some out) :
    ∃ z, read out.1 = some z := by
  induction l generalizing prev seq pending with
  | nil => contradiction
  | cons pair tail ih =>
    obtain ⟨x,y⟩ := pair
    rw [FieldStream.sample] at ok
    split at ok
    next =>
      simp only [FieldStream.fill_eq short,FieldStream.store_size] at ok
      let buf := (pending ++ (FieldStream.words y).filterMap FieldStream.candidate).take 16
      have bound : ∀ a ∈ buf, a < p :=
        fun a ha => next_words valid y a (List.mem_of_mem_take ha)
      have le : buf.length ≤ 16 := List.length_take_le ..
      split at ok
      next small =>
        change 4*buf.length < 64 at small
        exact ih y (seq+1) buf (by omega) bound ok
      next done =>
        change ¬ 4*buf.length < 64 at done
        have full : FieldDraw.Canonical buf := ⟨by omega,bound⟩
        obtain rfl := Option.some.inj ok
        change ∃ z, read (store buf) = some z
        rw [ChallengeFrames.stored full,FieldDraw.decode,dite_eq_left full]
        exact ⟨_,rfl⟩
    next => contradiction

variable {phase : Phase} {label : ByteArray} {prev : Block} {seq : ℕ} {l : Tape}
         {out : FieldStream.Result}

theorem exact_result (room : fits l)
    (ok : FieldStream.sample (name phase) label prev seq ByteArray.empty l = some out) :
    ∃ z, out.1 = store (FieldDraw.encode z) ∧
      FieldDraw.consume OracleAddress.wire phase (view label) (digest prev) seq [] (log l) =
        some (z,digest out.2.1,out.2.2.1,log out.2.2.2) := by
  obtain ⟨z,h⟩ := emitted (name phase) label prev seq [] (by decide) (by simp) l ok
  refine ⟨z,ChallengeFrames.canonical h,?_⟩
  rw [parser phase label prev seq [] (by decide) (by simp) l room,
    FieldStream.store,ok,Option.bind_some,result,h]
  rfl

theorem suffix {domain pending : ByteArray}
    (ok : FieldStream.sample domain label prev seq pending l = some out) :
    out.2.2.2 <:+ l := by
  induction l generalizing prev seq pending with
  | nil => contradiction
  | cons pair tail ih =>
    obtain ⟨x,y⟩ := pair
    rw [FieldStream.sample] at ok
    split at ok
    next =>
      dsimp only at ok
      split at ok
      · exact (ih ok).trans (List.suffix_cons _ _)
      · obtain rfl := Option.some.inj ok
        exact List.suffix_cons _ _
    next => contradiction

theorem round_iff {taken rest : Tape} {answer : Block} {j : ℕ} {z : E16}
    (room : fits (taken ++ rest)) :
    FieldStream.sample (name phase) label prev seq ByteArray.empty (taken ++ rest) =
        some (store (FieldDraw.encode z),answer,j,rest) ↔
      ProductGrammar.Round phase (view label) (digest prev) seq (log taken) z (digest answer) j := by
  have split : log (taken ++ rest) = log taken ++ log rest := by simp only [log,List.map_append]
  have parse := parser phase label prev seq [] (by decide) (by simp) _ room
  rw [FieldStream.store,split] at parse
  constructor
  · intro step
    rw [step,Option.bind_some,result] at parse
    simp only [ChallengeFrames.encoded,Option.map_some] at parse
    obtain ⟨used,eq,frames,value,minimal⟩ := (FieldDraw.specification _).mp parse
    cases List.append_cancel_right eq
    exact ⟨frames,value,minimal⟩
  · intro run
    have readout := run.read (log rest)
    rw [parse,Option.bind_eq_some_iff] at readout
    obtain ⟨⟨buf,last,n,tail⟩,ok,parsed⟩ := readout
    rw [result,Option.map_eq_some_iff] at parsed
    obtain ⟨w,success,same⟩ := parsed
    simp only [Prod.mk.injEq] at same
    obtain ⟨rfl,state,rfl,logs⟩ := same
    have endEq : tail = rest := by
      obtain ⟨front,he⟩ := suffix ok
      have m := congrArg List.length logs
      simp only [log,List.length_map] at m
      exact List.append_inj_right' he m
    have bytes : buf = store (FieldDraw.encode w) := ChallengeFrames.canonical success
    rw [ok,bytes,ChallengeFrames.distinct state,endEq]

theorem consumed (room : fits l)
    (ok : FieldStream.sample (name phase) label prev seq ByteArray.empty l = some out) :
    ∃ (taken : Tape) (z : E16), l = taken ++ out.2.2.2 ∧ taken ≠ [] ∧
      out.1 = store (FieldDraw.encode z) ∧ out.2.2.1 = seq + taken.length ∧
      ProductGrammar.Round phase (view label) (digest prev) seq (log taken) z
        (digest out.2.1) out.2.2.1 := by
  obtain ⟨taken,eq⟩ := suffix ok
  obtain ⟨z,bytes,_⟩ := exact_result room ok
  subst l
  obtain ⟨buf,last,n,rest⟩ := out
  change buf = _ at bytes
  subst buf
  have r := (round_iff room).mp ok
  refine ⟨taken,z,rfl,?_,rfl,?_,r⟩
  · exact fun h => r.nonempty (by rw [h];rfl)
  · simpa only [log,List.length_map] using FieldDraw.counters r.frames

theorem draw {s : HashDependencies.Layout Address Digest} {parse : Parser s}
    {d : DB Address} {probe : Probe s} {x : ByteArray} {y : Block}
    (seen : Recorded parse d probe (digest y)) (room : fits ((x,y)::l))
    (ok : FieldStream.sample (name phase) label prev seq ByteArray.empty ((x,y)::l) =
      some out) :
    ∃ z, out.1 = store (FieldDraw.encode z) ∧ Draw parse d probe FieldDraw.encode z := by
  obtain ⟨z,bytes,pass⟩ := exact_result room ok
  rw [show log ((x,y)::l) = (key x,digest y)::log l from rfl] at pass
  exact ⟨z,bytes,FieldDraw.parsed seen pass⟩

end
end ChallengeReplay
