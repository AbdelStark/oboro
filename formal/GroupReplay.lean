import LinkedSuffix

/-! Ordered stripes of the public verifier. Each stripe carries its own
history and a row carries its activation through all stripes. -/
namespace GroupReplay
open CausalEvaluation (Accepted Graph Failure)
open JointInputs (History)
noncomputable section
set_option maxHeartbeats 650000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {R H : Type} {src : IndexedParser.SourceId} {f : DecodedProjection.DecodeTile}
    {tape db : History}

abbrev Stripe (R H : Type) := R → H → Graph (R × H)

/-- The reference order processes one row through all the layers. -/
def row : List (Stripe R H) → List H → R → Option (R × List H)
  | [], [], r => some (r,[])
  | step::steps, h::hs, r => do
    let (a,t) ← CausalEvaluation.exact (step r h)
    let (b,ts) ← row steps hs a
    return (b,t::ts)
  | _,_,_ => none

def serial (steps : List (Stripe R H)) : List H → List R → Option (List R × List H)
  | hs, [] => some ([],hs)
  | hs, r::rs => do
    let (y,ts) ← row steps hs r
    let (ys,us) ← serial steps ts rs
    return (y::ys,us)

/-- The worker handling a group advances one stripe across the group's rows. -/
inductive Across (src : IndexedParser.SourceId) (f : DecodedProjection.DecodeTile)
    (tape db : History) (step : Stripe R H) : H → List R → List R → H → Prop where
  | nil {h} : Across src f tape db step h [] [] h
  | cons {r h a t rs ys u} :
      Accepted src f tape db (step r h) (a,t) →
      Across src f tape db step t rs ys u →
      Across src f tape db step h (r::rs) (a::ys) u

inductive Group (src : IndexedParser.SourceId) (f : DecodedProjection.DecodeTile)
    (tape db : History) : List (Stripe R H) → List H → List R → List R → List H → Prop where
  | nil {xs} : Group src f tape db [] [] xs xs []
  | cons {step steps h t hs ts xs ys zs} :
      Across src f tape db step h xs ys t →
      Group src f tape db steps hs ys zs ts →
      Group src f tape db (step::steps) (h::hs) xs zs (t::ts)

variable {steps : List (Stripe R H)} {hs ts us : List H} {xs ys zs : List R} {r : R}

/-- A successful first row can be removed from every worker's trace. -/
theorem peel (safe : ¬ Failure src f tape db)
    (ev : Group src f tape db steps hs (r::xs) ys ts) :
    ∃ y rs mid, ys = y::rs ∧ row steps hs r = some (y,mid) ∧
      Group src f tape db steps mid xs rs ts := by
  induction steps generalizing hs ts r ys xs with
  | nil => cases ev; exact ⟨_,_,_,rfl,rfl,.nil⟩
  | cons step steps ih =>
    cases ev with
    | @cons _ _ h _ _ _ _ _ _ left down =>
      cases left with
      | @cons _ _ a t _ zs _ checked later =>
        have one : CausalEvaluation.exact (step r h) = some (a,t) :=
          Classical.byContradiction fun bad => safe (.inl ⟨_,_,_,checked,bad⟩)
        obtain ⟨y,rs,mid,rfl,head,tail⟩ := ih down
        refine ⟨y,rs,t::mid,rfl,?_,.cons later tail⟩
        rw [row,one]
        simp only [Option.bind_eq_bind,Option.bind_some,head]
        rfl

theorem empty (ev : Group src f tape db steps hs [] ys ts) : ys = [] ∧ ts = hs := by
  induction steps generalizing hs ts ys with
  | nil => cases ev; exact ⟨rfl,rfl⟩
  | cons step steps ih =>
    cases ev with
    | cons left down =>
      cases left
      obtain ⟨rfl,rfl⟩ := ih down
      exact ⟨rfl,rfl⟩

theorem ordered (safe : ¬ Failure src f tape db)
    (ev : Group src f tape db steps hs xs ys ts) :
    serial steps hs xs = some (ys,ts) := by
  induction xs generalizing hs ys with
  | nil =>
    obtain ⟨rfl,rfl⟩ := empty ev
    rfl
  | cons x xs ih =>
    obtain ⟨y,rs,mid,rfl,head,tail⟩ := peel safe ev
    rw [serial,head]
    simp only [Option.bind_eq_bind,Option.bind_some,ih tail]
    rfl

theorem append (steps : List (Stripe R H)) (hs : List H) (xs rs : List R) :
    serial steps hs (xs++rs) = (do
      let (ys,mid) ← serial steps hs xs
      let (tail,last) ← serial steps mid rs
      return (ys++tail,last)) := by
  induction xs generalizing hs with
  | nil =>
    simp only [serial,List.nil_append,Option.bind_eq_bind,Option.bind_some]
    cases serial steps hs rs with
    | none => rfl
    | some res => cases res; rfl
  | cons x xs ih =>
    rw [List.cons_append,serial,serial]
    cases row steps hs x with
    | none => rfl
    | some res =>
      obtain ⟨y,mid⟩ := res
      simp only [Option.bind_eq_bind,Option.bind_some,ih]
      cases serial steps mid xs with
      | none => rfl
      | some res =>
        obtain ⟨z,next⟩ := res
        simp only [Option.bind_some,Option.pure_def]
        cases serial steps next rs with
        | none => rfl
        | some res => cases res; rfl

/-- The receiving group takes the preceding group's history at
each stripe. No order is imposed on operations on disjoint stripes. -/
inductive Groups (src : IndexedParser.SourceId) (f : DecodedProjection.DecodeTile)
    (tape db : History) (steps : List (Stripe R H)) :
    List H → List (List R) → List (List R) → List H → Prop where
  | nil {hs : List H} : Groups src f tape db steps hs [] [] hs
  | cons {hs ts us : List H} {xs ys : List R} {more rest : List (List R)} :
      Group src f tape db steps hs xs ys ts →
      Groups src f tape db steps ts more rest us →
      Groups src f tape db steps hs (xs::more) (ys::rest) us

variable {input output : List (List R)}
theorem replay (safe : ¬ Failure src f tape db)
    (ev : Groups src f tape db steps hs input output ts) :
    serial steps hs input.flatten = some (output.flatten,ts) := by
  induction ev with
  | nil => rfl
  | cons group _ ih =>
    rw [List.flatten_cons,List.flatten_cons,append,ordered safe group]
    simp only [Option.bind_eq_bind,Option.bind_some,ih]
    rfl

/-- The caller supplies the last prompt row. The last winner never
becomes an input. Passing the previous output to feed includes the
position and any deterministic embedding lookup at the next step. -/
def given (feed : R → R) : R → List R → List R
  | _, [] => []
  | r, y::ys => r :: given feed (feed y) ys

def greedy (steps : List (Stripe R H)) (feed : R → R) :
    List H → R → ℕ → Option (List R × List H)
  | hs, _, 0 => some ([],hs)
  | hs, r, n+1 => do
    let (y,mid) ← row steps hs r
    let (ys,last) ← greedy steps feed mid (feed y) n
    return (y::ys,last)

theorem feedback (feed : R → R)
    (ok : serial steps hs (given feed r ys) = some (ys,ts)) :
    greedy steps feed hs r ys.length = some (ys,ts) := by
  induction ys generalizing hs r with
  | nil => exact ok
  | cons y ys ih =>
    rw [given,serial] at ok
    simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Prod.exists,
      Option.pure_def,Option.some.injEq,Prod.mk.injEq,List.cons.injEq] at ok
    obtain ⟨_,mid,one,_,_,tail,⟨rfl,rfl⟩,rfl⟩ := ok
    rw [List.length_cons,greedy,one]
    simp only [Option.bind_eq_bind,Option.bind_some,ih tail]
    rfl

def complete (steps : List (Stripe R H)) (feed : R → R) (hs : List H)
    (prompt : List R) (lastPrompt : R) (n : ℕ) : Option (List R × List H) := do
  let (warm,mid) ← serial steps hs prompt
  let (tail,last) ← greedy steps feed mid lastPrompt n
  return (warm++tail,last)

theorem count (ok : serial steps hs xs = some (ys,ts)) : ys.length = xs.length := by
  induction xs generalizing hs ys with
  | nil => cases ok; rfl
  | cons r rs ih =>
    rw [serial] at ok
    simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Prod.exists,
      Option.pure_def,Option.some.injEq,Prod.mk.injEq] at ok
    obtain ⟨_,_,_,_,_,more,rfl,rfl⟩ := ok
    rw [List.length_cons,List.length_cons,ih more]

theorem matched (safe : ¬ Failure src f tape db)
    (ev : Groups src f tape db steps hs input output ts)
    (feed : R → R) (prompt warm reply : List R) (lastPrompt : R)
    (fix : input.flatten = prompt ++ given feed lastPrompt reply)
    (out : output.flatten = warm ++ reply) (len : warm.length = prompt.length) :
    complete steps feed hs prompt lastPrompt reply.length = some (output.flatten,ts) := by
  have ok := replay safe ev
  rw [fix,out,append] at ok
  simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Prod.exists,
    Option.pure_def,Option.some.injEq,Prod.mk.injEq] at ok
  obtain ⟨front,mid,one,tail,_,two,parts,rfl⟩ := ok
  have same := (count one).trans len.symm
  have e := congrArg (List.take warm.length) parts
  have l := List.take_left (l₁ := front) (l₂ := tail)
  rw [same] at l
  simp only [l,List.take_left] at e
  subst front
  have eq := List.append_cancel_left parts
  subst tail
  unfold complete
  rw [one,out]
  simp only [Option.bind_eq_bind,Option.bind_some,feedback feed two]
  rfl

theorem failure
    (ev : Groups src f tape db steps hs input output ts)
    (feed : R → R) (prompt warm reply : List R) (lastPrompt : R)
    (fix : input.flatten = prompt ++ given feed lastPrompt reply)
    (out : output.flatten = warm ++ reply) (len : warm.length = prompt.length)
    (wrong : complete steps feed hs prompt lastPrompt reply.length ≠ some (output.flatten,ts)) :
    Failure src f tape db :=
  Classical.byContradiction fun safe =>
    wrong (matched safe ev feed prompt warm reply lastPrompt fix out len)

end
end GroupReplay
