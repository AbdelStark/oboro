import ProjectionBlock

/-! Indexed public BF16. Eight independent groups of four layer histories.
Reference computation uses registered tensors with no tiles or transcript. -/
namespace LayerSchedule
open ProjectionBlock (Vec Layer History Operators step run finish norm oracle)
open WeightRows (Files)
open ModelImage (Image)
open GroupReplay (Stripe row serial greedy complete)
open FourLayers (Four flat pack bind)
open ArchiveReplay (chain)
open FrozenDecoder (Source)
open ArchiveTape (Session)
open ArchiveSession (Program Trace Audit)
open EmbeddingPaths (Row Registered)
open Bf16Grid (Word)
open FrozenRelease (Vocabulary token)
open ReplyFeedback (start)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

variable {o : Operators} {x : Image} {f : Files}

def layer (o : Operators) (x : Image) (f : Files) (l : Layer) : Stripe Vec History :=
  fun a h => chain (step o x f l a h) fun p =>
    if l.val = 31 then chain (finish x f o p.1) fun z => .finish (z,p.2)
    else .finish p

def direct (o : Operators) (x : Image) (f : Files) (l : Layer) (a : Vec) (h : History) :
    Option (Vec × History) :=
  (run o x f l a h).bind fun p =>
    if l.val = 31 then ((norm o x 64 p.1).bind (oracle f 224)).bind fun z => some (z,p.2)
    else some p

theorem single (o : Operators) (x : Image) (f : Files) (l : Layer) (a : Vec) (h : History) :
    CausalEvaluation.exact (layer o x f l a h) = direct o x f l a h := by
  rw [layer,bind,ProjectionBlock.block,direct]
  by_cases eq : l.val = 31
  · simp only [ite_eq_left eq,bind,ProjectionBlock.logits,CausalEvaluation.exact]
  · simp only [ite_eq_right eq,CausalEvaluation.exact]

theorem advance {l : Layer} {a b : Vec} {h t : History}
    (ev : direct o x f l a h = some (b,t)) :
    t.length = h.length + 1 ∧ ∃ c, t = h ++ [c] := by
  rw [direct,Option.bind_eq_some_iff] at ev
  obtain ⟨⟨d,u⟩,r,z⟩ := ev
  have p := ProjectionBlock.progress r
  split at z
  · rw [Option.bind_eq_some_iff] at z
    obtain ⟨_,_,eq⟩ := z
    cases eq; exact p
  · cases z; exact p

def group (i : Fin 8) : Four Layer :=
  (⟨4*i.val,by omega⟩,⟨4*i.val+1,by omega⟩,⟨4*i.val+2,by omega⟩,⟨4*i.val+3,by omega⟩)

def bundle {A B : Type} (p : A → B) (a : Four A) : Four B :=
  (p a.1,p a.2.1,p a.2.2.1,p a.2.2.2)

theorem flatten {A B : Type} (p : A → B) (xs : List (Four A)) :
    flat (xs.map (bundle p)) = (flat xs).map p := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    change _::_::_::_::flat (xs.map (bundle p)) = _::_::_::_::(flat xs).map p
    rw [ih]
    rfl

def groups := (List.finRange 8).map group
def steps (o : Operators) (x : Image) (f : Files) := groups.map (bundle (layer o x f))

theorem layers : flat groups = List.finRange 32 := by decide

theorem order (o : Operators) (x : Image) (f : Files) :
    flat (steps o x f) = (List.finRange 32).map (layer o x f) := by
  rw [steps,flatten,layers]

def fresh : List (Four History) := List.replicate 8 ([],[],[],[])

theorem startEmpty : flat fresh = List.replicate 32 [] := by rfl

def forward (o : Operators) (x : Image) (f : Files) :
    List Layer → List History → Vec → Option (Vec × List History)
  | [], [], a => some (a,[])
  | l::ls, h::hs, a => do
    let (b,t) ← direct o x f l a h
    let (c,ts) ← forward o x f ls hs b
    return (c,t::ts)
  | _,_,_ => none

theorem rowEval (o : Operators) (x : Image) (f : Files)
    (ls : List Layer) (hs : List History) (a : Vec) :
    row (ls.map (layer o x f)) hs a = forward o x f ls hs a := by
  induction ls generalizing hs a with
  | nil => cases hs <;> rfl
  | cons l ls ih =>
    cases hs with
    | nil => rfl
    | cons h hs => simp only [List.map_cons,row,single,forward,ih]

def ready (n : ℕ) (hs : List History) := ∀ h ∈ hs, h.length = n

variable {ls : List Layer} {hs ts : List History} {n : ℕ} {a b : Vec}

theorem tick (ev : forward o x f ls hs a = some (b,ts)) (ok : ready n hs) :
    ts.length = ls.length ∧ ready (n+1) ts := by
  induction ls generalizing hs ts a with
  | nil =>
    cases hs with
    | nil => cases ev; exact ⟨rfl,by simp [ready]⟩
    | cons => contradiction
  | cons l ls ih =>
    cases hs with
    | nil => contradiction
    | cons h hs =>
      rw [forward] at ev
      simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Prod.exists,
        Option.pure_def,Option.some.injEq,Prod.mk.injEq] at ev
      obtain ⟨_,u,p,_,_,q,rfl,rfl⟩ := ev
      have tail := ih q (fun k m => ok k (List.mem_cons_of_mem _ m))
      refine ⟨by rw [List.length_cons,List.length_cons,tail.1],?_⟩
      intro k m
      rcases List.mem_cons.mp m with h'|h'
      · rw [h',(advance p).1,ok h List.mem_cons_self]
      · exact tail.2 k h'

def sequence (o : Operators) (x : Image) (f : Files) :
    List History → List Vec → Option (List Vec × List History)
  | h, [] => some ([],h)
  | h, a::as => do
    let (b,t) ← forward o x f (List.finRange 32) h a
    let (bs,u) ← sequence o x f t as
    return (b::bs,u)

def generate (o : Operators) (x : Image) (f : Files) (feed : Vec → Vec) :
    List History → Vec → ℕ → Option (List Vec × List History)
  | h, _, 0 => some ([],h)
  | h, a, n+1 => do
    let (b,t) ← forward o x f (List.finRange 32) h a
    let (bs,u) ← generate o x f feed t (feed b) n
    return (b::bs,u)

variable {as bs : List Vec} {feed : Vec → Vec}

theorem many (o : Operators) (x : Image) (f : Files) (hs : List History) (as : List Vec) :
    serial (flat (steps o x f)) hs as = sequence o x f hs as := by
  induction as generalizing hs with
  | nil => rfl
  | cons a as ih =>
    rw [serial,sequence]
    simp only [ih]
    rw [order,rowEval]

theorem loop (o : Operators) (x : Image) (f : Files)
    (hs : List History) (a : Vec) (n : ℕ) (feed : Vec → Vec) :
    greedy (flat (steps o x f)) feed hs a n = generate o x f feed hs a n := by
  induction n generalizing hs a with
  | zero => rfl
  | succ n ih =>
    rw [greedy,generate]
    simp only [ih]
    rw [order,rowEval]

theorem manyTick (ev : sequence o x f hs as = some (bs,ts))
    (size : hs.length = 32) (ok : ready n hs) :
    ts.length = 32 ∧ ready (n+as.length) ts := by
  induction as generalizing hs bs n with
  | nil => cases ev; exact ⟨size,ok⟩
  | cons a as ih =>
    rw [sequence] at ev
    simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Prod.exists,
      Option.pure_def,Option.some.injEq,Prod.mk.injEq] at ev
    obtain ⟨_,_,p,_,_,q,_,rfl⟩ := ev
    obtain ⟨m,r⟩ := tick p ok
    rw [List.length_finRange] at m
    rw [List.length_cons,show n + (as.length+1) = n+1+as.length by omega]
    exact ih q m r

theorem loopTick {count : ℕ} (ev : generate o x f feed hs a count = some (bs,ts))
    (size : hs.length = 32) (ok : ready n hs) :
    ts.length = 32 ∧ ready (n+count) ts := by
  induction count generalizing hs a bs n with
  | zero => cases ev; exact ⟨size,ok⟩
  | succ k ih =>
    rw [generate] at ev
    simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Prod.exists,
      Option.pure_def,Option.some.injEq,Prod.mk.injEq] at ev
    obtain ⟨_,_,p,_,_,q,_,rfl⟩ := ev
    obtain ⟨m,r⟩ := tick p ok
    rw [List.length_finRange] at m
    rw [show n + k.succ = n+1+k by omega]
    exact ih q m r

def initial (_ : ℕ) (emb : Row) : Vec := List.ofFn emb

def logits (a : Vec) (i : Vocabulary 128255) : Word := a[i.val]?.getD 32640

def infer (o : Operators) (x : Image) (f : Files) (w : ℕ → Row)
    (pre : List ℕ) (last : ℕ) : Option (List Vec × List History) := do
  let (warm,h) ← sequence o x f (List.replicate 32 []) (pre.map (start initial w))
  let (tail,t) ← generate o x f (start initial w ∘ token logits) h (start initial w last) 512
  return (warm++tail,t)

theorem finalSize {w : ℕ → Row} {pre : List ℕ} {last : ℕ}
    (ev : infer o x f w pre last = some (bs,ts)) (sz : pre.length = 511) :
    ts.length = 32 ∧ ready 1023 ts := by
  simp only [infer,Option.bind_eq_bind,Option.bind_eq_some_iff,Prod.exists,
    Option.pure_def,Option.some.injEq,Prod.mk.injEq] at ev
  obtain ⟨_,_,p,_,_,q,_,rfl⟩ := ev
  have empty : ready 0 (List.replicate 32 []) := by simp [ready]
  obtain ⟨m,r⟩ := manyTick p (by simp) empty
  rw [List.length_map,sz] at r
  exact loopTick q m r

variable {src : Fin 336 → Source} {tape : JointInputs.History} {s : Session src tape}
    {w : ℕ → Row} {reg : Registered tape (ModelImage.embeddingRoot s.x) w}

def program (s : Session src tape) (o : Operators) (w : ℕ → Row)
    (reg : Registered tape (ModelImage.embeddingRoot s.x) w) :
    Program s 128255 Vec (Four History) where
  w := w
  weights := reg
  init := initial
  steps := (steps o s.x s.files).map pack
  fresh := fresh
  logits := logits

def Result (s : Session src tape) (o : Operators) (w : ℕ → Row)
    (reg : Registered tape (ModelImage.embeddingRoot s.x) w)
    (traces : ∀ b, Trace s (program s o w reg) b) :=
  Audit s (program s o w reg) traces ∧
  ∀ b, infer o s.x s.files w (traces b).pre (traces b).last =
    some ((traces b).output.flatten,flat (traces b).ts) ∧
    (flat (traces b).ts).length = 32 ∧ ready 1023 (flat (traces b).ts)

theorem ordered {traces : ∀ b, Trace s (program s o w reg) b}
    (good : Audit s (program s o w reg) traces) :
    Result s o w reg traces := by
  refine ⟨good,fun b => ?_⟩
  have ev := (FourLayers.ordered (ps := steps o s.x s.files)
    good rfl (by simp [steps,groups]) b).2
  have result : infer o s.x s.files w (traces b).pre (traces b).last =
      some ((traces b).output.flatten,flat (traces b).ts) := by
    simpa only [program,startEmpty,complete,many,loop,infer] using ev
  exact ⟨result,finalSize result (traces b).promptSize⟩

open OracleAddress HashDependencies
open ModelImage (route)
open FrozenDecoder (fromBytes)
open ReceiptLog (calls)
open LoggedOracle (Gate Inputs selected)
open Cslib Cslib.Crypto.QROM Cslib.Quantum
open scoped BigOperators
variable {W : Type}

def Error (src : Fin 336 → Source) (tape : JointInputs.History) :=
  ReceiptLog.Bad src route tape ∨
    ∃ (s : Session src tape) (o : Operators) (w : ℕ → Row)
      (reg : Registered tape (ModelImage.embeddingRoot s.x) w)
      (traces : ∀ b, Trace s (program s o w reg) b), ¬ Result s o w reg traces

theorem sound (safe : HistorySupport.Safe route (fromBytes src) tape) :
    ¬ Error src tape := by
  have clean := ArchiveSession.sound safe
  rintro (raw | ⟨s,o,w,reg,traces,bad⟩)
  · exact clean (.inl raw)
  · exact clean (.inr ⟨s,_,_,program s o w reg,traces,fun audit => bad (ordered audit)⟩)

theorem correct (a : Inputs W) (fn : Functional (calls a))
    (ok : ¬ AuthenticatedGraph.win route (fromBytes src) a) :
    ¬ Error src (calls a) :=
  sound (HistorySupport.support a fn ok)

open Classical in
theorem bound [Fintype W] (src : Fin 336 → Source)
    (keep : Fin Calls → W → Bool) (work : W) (gates : ℕ → Gate Address Digest W Calls) :
    (𝔼 h : Address → Digest,
      Expose.chance (LoggedOracle.program (selected keep) OracleAddress.initial work gates)
        (fun a => Error src (calls a)) h) < 1 / 2^179 := by
  exact ReceiptLog.bound_of src route (Error src) correct keep work gates

end
end LayerSchedule
