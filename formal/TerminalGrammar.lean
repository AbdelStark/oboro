import IndexedRoute

/-! Recover the terminal PCS claim from the submitted algebraic transcript.
A successful prefix fixes its own end even if more records follow it. -/
namespace TerminalGrammar
open OracleAddress TranscriptHistory HashDependencies CheckpointCovers JointInputs JointPrefix
open ProductGrammar (Round matchWord)
open M31Tower (E16)
open TableShape (Assignment Model geometry)
open ExpansionMasks (octets)
open GroupedPoint (alpha lambdaAt multiplier)
open IndexedSteps (dot)
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {t : Address → Digest} {db past h : History} {k : ℕ} {prev last : Digest}

abbrev Readout := List E16 × E16 × Digest × ℕ × History

def read : ℕ → Digest → ℕ → E16 → History → Option Readout
  | 0,c,k,total,l => some ([],total,c,k,l)
  | n+1,c,k,total,(u,h)::(v,w)::l =>
    (matchWord c k u).bind fun p =>
    (matchWord h (k+1) v).bind fun q =>
    (FieldDraw.consume OracleAddress.wire .sumcheck ProductGrammar.label w (k+2) [] l).bind
      fun (z,last,j,rest) =>
      (read n last j (ProductReplay.eval total p q z) rest).bind fun (zs,finalValue,out,m,tail) =>
        some (z::zs,finalValue,out,m,tail)
  | _+1,_,_,_,_ => none

variable {zs : List E16} {finalValue total : E16} {out : Digest} {m : ℕ}

theorem received
    (sent : ProductGrammar.Sent h prev k zs total finalValue out m) (more : History) :
    read zs.length prev k total (h ++ more) = some (zs,finalValue,out,m,more) := by
  induction sent with
  | done => rfl
  | @step _ _ _ _ _ _ _ _ _ _ _ _ _ tail _ _ _ _ a b r _ ih =>
    simp only [List.length_cons,List.cons_append,List.append_assoc,read,a,b,
      r.read (tail ++ more),Option.bind_some,ih]

theorem decoded {n : ℕ} {more : History}
    (ok : read n prev k total h = some (zs,finalValue,out,m,more)) :
    zs.length = n ∧ ∃ used, h = used ++ more ∧
      ProductGrammar.Sent used prev k zs total finalValue out m := by
  induction n generalizing prev k total h zs with
  | zero =>
    simp only [read,Option.some.injEq,Prod.mk.injEq] at ok
    rcases ok with ⟨rfl,rfl,rfl,rfl,rfl⟩
    exact ⟨rfl,[],rfl,.done⟩
  | succ n ih =>
    match h with
    | [] | [_] => simp [read] at ok
    | (u,a)::(v,b)::tail =>
      rw [read,Option.bind_eq_some_iff] at ok
      obtain ⟨p,hp,r⟩ := ok
      rw [Option.bind_eq_some_iff] at r
      obtain ⟨q,hq,r⟩ := r
      rw [Option.bind_eq_some_iff] at r
      obtain ⟨⟨z,c,j,rest⟩,draw,r⟩ := r
      rw [Option.bind_eq_some_iff] at r
      obtain ⟨⟨xs,f,d,i,l⟩,rec,eq⟩ := r
      change some (z::xs,f,d,i,l) = some (zs,finalValue,out,m,more) at eq
      simp only [Option.some.injEq,Prod.mk.injEq] at eq
      rcases eq with ⟨rfl,rfl,rfl,rfl,rfl⟩
      obtain ⟨used,rfl,hf,hs,hm⟩ := (FieldDraw.specification _).mp draw
      obtain ⟨count,words,rfl,good⟩ := ih rec
      exact ⟨by simp [count],(u,a)::(v,b)::(used ++ words),by simp,.step hp hq ⟨hf,hs,hm⟩ good⟩

/-- The terminal value is one canonical extension element with no padding. -/
def message (c : Digest) (n : ℕ) (u : E16) : Event :=
  ⟨c,n+1,octets ("data".toList.map Char.toNat),
    octets ("indexed-terminal".toList.map Char.toNat),List.ofFn (FieldDraw.wire u)⟩

theorem valid (c : Digest) (n : ℕ) (u : E16) (room : n+1 < 2^64) :
    (message c n u).valid := by
  refine ⟨room, ?_, ?_, ?_⟩
  · change Valid (octets ("data".toList.map Char.toNat))
    unfold Valid
    decide +kernel
  · change Valid (octets ("indexed-terminal".toList.map Char.toNat))
    unfold Valid
    decide +kernel
  · change Valid (List.ofFn (FieldDraw.wire u))
    simp only [Valid, List.length_ofFn]
    decide

def Terminal (c : Digest) (k : ℕ) (x : Address) (u : E16) :=
  k+1 < 2^64 ∧ x.val = (message c k u).wire

theorem single {x : Address} {u v : E16}
    (a : Terminal prev k x u) (b : Terminal prev k x v) : u = v := by
  have eq := injective (valid _ _ _ a.1) (valid _ _ _ b.1) (a.2.symm.trans b.2)
  have he : List.ofFn (FieldDraw.wire u) = List.ofFn (FieldDraw.wire v) :=
    congrArg Event.data eq
  have hw := List.ofFn_injective he
  apply Option.some.inj
  rw [← FieldDraw.wire_decode u, ← FieldDraw.wire_decode v, hw]

theorem extend {x : Address} {u : E16}
    (chain : Chain t db k prev past)
    (ok : Terminal prev k x u) (seen : (x,last) ∈ db) :
    Chain t db (k+1) last (past ++ [(x,last)]) := by
  have hv := valid prev k u ok.1
  have bind : x = frame _ hv := Subtype.ext ok.2
  subst x
  exact .step chain _ hv rfl rfl (by dsimp only [message]; decide +kernel)
    (by dsimp only [message]; decide +kernel) _ seen

variable {positions width ranks : ℕ}

/-- A discrepancy on the zero-placeholder array is still a discrepancy
when the real coordinates are recovered from the transcript. -/
theorem transport {a b : TableShape.Geometry} (eq : a = b)
    {d : Model positions width (Fin ranks) a} {e : Model positions width (Fin ranks) b}
    (same : HEq d e) {u : TableShape.ArrayAt a positions} {v : TableShape.ArrayAt b positions}
    (left : TableShape.Represents d 0 u) (right : TableShape.Represents e 0 v)
    (bad : ∃ j, PointGrammar.errors u j ≠ 0) : ∃ j, PointGrammar.errors v j ≠ 0 := by
  subst b
  cases eq_of_heq same
  rw [← TableShape.one left right]
  exact bad

variable (lo hi pos : List E16) (d : Model positions width (Fin ranks) (geometry lo hi pos))

def array := PointGrammar.indexed lo hi pos d.slot d.sched d.w d.inputs d.rank d.reported


variable {f : Decode} {tile : Fin 336} {pcs : Grammar t} {e : Dispute}
    {bs : List Bytes} {rs : List Request}

def Matches (e : Dispute) : Prop :=
  lo.length = (zeros e.low).length ∧ hi.length = (zeros e.high).length ∧
  pos.length = (zeros e.pos).length ∧ e.positions = positions ∧
  e.width = width ∧ e.ranks = ranks ∧ HEq d e.data

theorem prepared (ok : JointPrefix.check past = some (rs,prev))
    (seen : List.Forall₂ (Attached db) rs bs)
    (dec : f tile past bs = some e)
    (agree : Matches lo hi pos d e) :
    MixGrammar.Placed (IndexedRoute.route f pcs) tile db past
      (TableShape.run lo hi pos d t prev 330) ∧
    ∃ j, PointGrammar.errors (array lo hi pos d 0) j ≠ 0 := by
  obtain ⟨hl,hh,hp,rfl,rfl,rfl,fixed⟩ := agree
  constructor
  · rw [TableShape.causal hl hh hp fixed]
    exact IndexedRoute.ready ok seen dec
  · exact transport (TableShape.same hl hh hp).symm fixed.symm
      (TableShape.represents _ _ _ e.data _) (TableShape.represents _ _ _ d _) e.wrong

local notation "A" => array lo hi pos d
local notation "D" => PointGrammar.errors (A 0)

def factor (x : Assignment (geometry lo hi pos) positions) (z : E16) :=
  ProductReplay.factor (lo++hi) pos (alpha x) (lambdaAt x d.slot) d.rank
    (fun p j => multiplier x (d.sched p j) z)

theorem replay {mixLog used log : History} {c h w : Digest} {s j : ℕ} {u a : Address}
    {v : PointGrammar.Words} {z reported : E16} {x : Assignment (geometry lo hi pos) positions}
    (sub : past ⊆ db) (ok : JointPrefix.check past = some (rs,prev))
    (seen : List.Forall₂ (Attached db) rs bs)
    (dec : f tile past bs = some e)
    (agree : Matches lo hi pos d e)
    (members : mixLog ++ (u,h)::(used ++ log) ⊆ db)
    (streams : MixGrammar.Sent (MixGrammar.indexed lo.length D) x
      (MixGrammar.order (lo++hi).length positions) mixLog prev 330 c s)
    (msg : PointGrammar.word c s u = some v) (middle : PointGrammar.Middle (A x) v)
    (r : Round .sumcheck PointGrammar.label h (s+1) used z last j)
    (sent : ProductGrammar.Sent log last j ((lo++hi)++pos)
      ((PointGrammar.polynomial v).eval z) finalValue out m)
    (endMsg : Terminal out m a reported) (terminalSeen : (a,w) ∈ db)
    (accepted : OpeningReplay.Accepted finalValue (factor lo hi pos d x z) reported) :
    Replay (parser (IndexedRoute.route f pcs)) db
      (reported ≠ dot (ProductReplay.vector lo pos z d.inputs) (ProductReplay.weights lo hi z d.w)) ∧
    Chain t db (m+1) w (past ++ mixLog ++ (u,h)::(used ++ log) ++ [(a,w)]) := by
  obtain ⟨placed,wrong⟩ := prepared lo hi pos d (pcs := pcs) ok seen dec agree
  have chain := (JointPrefix.entry t sub ok).2.1
  obtain ⟨loss,full⟩ := PointGrammar.after lo hi pos d.slot d.sched d.w d.inputs d.rank
    d.reported chain placed wrong members streams msg middle r sent
  refine ⟨?_,extend full endMsg terminalSeen⟩
  exact OpeningReplay.loss (factor := factor lo hi pos d x z) loss accepted

section
variable {rows : ℕ}
open GroupedPoint (Cells Challenges)

theorem labels {l : List (Challenges rows (Fin positions))} {low : ℕ}
    {d d' : Cells rows (Fin positions) → E16} {x : Challenges rows (Fin positions) → E16}
    (sent : MixGrammar.Sent (MixGrammar.indexed low d) x l h prev k out m) :
    MixGrammar.Sent (MixGrammar.indexed low d') x l h prev k out m := by
  induction sent with
  | nil => exact .nil
  | cons r _ ih => exact .cons r ih

abbrev Output (rows positions : ℕ) :=
  (Challenges rows (Fin positions) → E16) × E16 × List E16 × E16 × Digest × ℕ × History

open Classical in
def value (c : Digest) (n : ℕ) (u : Address) : Option E16 :=
  if h : ∃ v, Terminal c n u v then some h.choose else none

theorem terminalValue {addr : Address} {v : E16} (ok : Terminal prev k addr v) :
    value prev k addr = some v := by
  have yes := Exists.intro _ ok
  rw [value, dite_eq_left yes,single (Exists.choose_spec yes) ok]

/-- Recover exactly the data used to start the opening, including
the position of the next frame, without parameters from the future. -/
def decode (low rows positions n : ℕ) (prev : Digest) (l : History) :
    Option (Output rows positions) :=
  match MixGrammar.scan (fun _ _ => false) (MixGrammar.indexed low 0) initial
      (MixGrammar.order rows positions) [] 0 prev 330 l with
  | some (.finish x c s ((u,h)::more)) =>
    (PointGrammar.word c s u).bind fun v =>
    (FieldDraw.consume OracleAddress.wire .sumcheck PointGrammar.label h (s+1) [] more).bind
      fun (z,last,j,log) =>
      (read n last j ((PointGrammar.polynomial v).eval z) log).bind fun
        | (zs,_,out,m,(a,w)::tail) =>
          (value out m a).map fun reported => (x,z,zs,reported,w,m+1,tail)
        | _ => none
  | _ => none

theorem boundary {low : ℕ} {mixLog used log : History} {c h w : Digest} {s j : ℕ} {u a : Address}
    {v : PointGrammar.Words} {z reported : E16} {x : Challenges rows (Fin positions) → E16}
    {d : Cells rows (Fin positions) → E16}
    (streams : MixGrammar.Sent (MixGrammar.indexed low d) x
      (MixGrammar.order rows positions) mixLog prev 330 c s)
    (msg : PointGrammar.word c s u = some v)
    (r : Round .sumcheck PointGrammar.label h (s+1) used z last j)
    (sent : ProductGrammar.Sent log last j zs
      ((PointGrammar.polynomial v).eval z) finalValue out m)
    (endMsg : Terminal out m a reported) (tail : History) :
    decode low rows positions zs.length prev
      (mixLog ++ (u,h)::(used ++ log) ++ [(a,w)] ++ tail) =
      some (x,z,zs,reported,w,m+1,tail) := by
  have front := MixGrammar.received (t := fun _ _ => false) (x := 0) (done := [])
    (labels (d' := 0) streams) initial ((u,h)::(used ++ (log ++ (a,w)::tail)))
    (fun i bad => (bad (MixGrammar.all i)).elim)
  simp only [decode,List.append_assoc,List.cons_append,List.nil_append,front,msg,
    Option.bind_some,r.read (log ++ (a,w)::tail),received sent ((a,w)::tail),
    terminalValue endMsg, Option.map_some]
end

end
end TerminalGrammar
