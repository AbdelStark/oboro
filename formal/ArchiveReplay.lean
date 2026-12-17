import ArchiveTape

/-! A finite stream of claimed dot products. The next edge can
depend on every earlier answer in the group. -/
namespace ArchiveReplay
open JointInputs (History)
open HashDependencies (Functional)
open ModelImage (route)
open FrozenDecoder (Source fromBytes)
open CausalEvaluation (Edge Graph Accepted)
open GroupReplay (Across Group Groups Stripe)
open ArchiveTape (Session Answer)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 512
set_option maxRecDepth 8192

variable {src : Fin 336 → Source} {tape db : History}
    {s : Session src tape} {b : Fin 5} {R H A B : Type}

/-- Consume exactly the supplied replies, recording every question.
Truncation and extra words both fail. -/
def play : Graph A → List ℕ → Option (A × List (Edge × ℕ))
  | .finish a, [] => some (a,[])
  | .ask e k, u::us => do
    let (a,t) ← play (k u) us
    return (a,(e,u)::t)
  | _, _ => none

def chain : Graph A → (A → Graph B) → Graph B
  | .finish a, f => f a
  | .ask e k, f => .ask e (fun u => chain (k u) f)

theorem split {g : Graph A} {f : A → Graph B} {z : B}
    (acc : Accepted route (fromBytes src) tape db (chain g f) z) :
    ∃ a, Accepted route (fromBytes src) tape db g a ∧
      Accepted route (fromBytes src) tape db (f a) z := by
  induction g with
  | finish x => exact ⟨x,.finish _,acc⟩
  | ask e k ih =>
    rw [chain] at acc
    cases acc with
    | @ask _ _ u _ ok rest =>
      obtain ⟨a,p,q⟩ := ih u rest
      exact ⟨a,.ask ok p,q⟩

theorem path {g : Graph A} {a : A} {us : List ℕ} {trace : List (Edge × ℕ)}
    (ev : play g us = some (a,trace)) (checked : ∀ p ∈ trace, Answer s b p.1 p.2)
    (fn : Functional tape) (clean : ¬ AuthenticatedGraph.Alias tape)
    (keep : OrdinaryCalls.Keeps tape db) (sub : db ⊆ tape) :
    Accepted route (fromBytes src) tape db g a := by
  induction g generalizing us trace with
  | finish x =>
    cases us <;> simp only [play,Option.some.injEq,Prod.mk.injEq,reduceCtorEq] at ev
    obtain ⟨rfl,_⟩ := ev
    exact .finish x
  | ask e k ih =>
    cases us with
    | nil => cases ev
    | cons h t =>
      simp only [play,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def] at ev
      obtain ⟨⟨y,tail⟩,hp,he⟩ := ev
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj he)
      exact .ask (ArchiveTape.receipt (checked _ (List.mem_cons_self ..)) fn clean keep sub)
        (ih h hp fun p h => checked p (List.mem_cons_of_mem _ h))

def stripe (step : Stripe R H) : H → List R → Graph (List R × H)
  | h, [] => .finish ([],h)
  | h, r::rs => chain (step r h) fun p =>
    chain (stripe step p.2 rs) fun q => .finish (p.1::q.1,q.2)

def group : List (Stripe R H) → List H → List R → Graph (Option (List R × List H))
  | [], [], xs => .finish (some (xs,[]))
  | step::steps, h::hs, xs => chain (stripe step h xs) fun p =>
    chain (group steps hs p.1) fun q => .finish (q.map fun z => (z.1,p.2::z.2))
  | _,_,_ => .finish none

def batch (steps : List (Stripe R H)) :
    List H → List (List R) → Graph (Option (List (List R) × List H))
  | hs, [] => .finish (some ([],hs))
  | hs, xs::more => chain (group steps hs xs) fun
    | none => .finish none
    | some (ys,ts) => chain (batch steps ts more) fun q =>
      .finish (q.map fun z => (ys::z.1,z.2))

private theorem done {x y : A}
    (ev : Accepted route (fromBytes src) tape db (.finish x) y) : x = y := by
  cases ev
  rfl

theorem across {step : Stripe R H} {h t : H} {xs ys : List R}
    (ev : Accepted route (fromBytes src) tape db (stripe step h xs) (ys,t)) :
    Across route (fromBytes src) tape db step h xs ys t := by
  induction xs generalizing h ys with
  | nil =>
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (done ev)
    exact .nil
  | cons x xs ih =>
    rw [stripe] at ev
    obtain ⟨⟨a,u⟩,p,next⟩ := split ev
    obtain ⟨⟨bs,v⟩,q,last⟩ := split next
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (done last)
    exact .cons p (ih q)

theorem one {steps : List (Stripe R H)} {hs ts : List H} {xs ys : List R}
    (ev : Accepted route (fromBytes src) tape db (group steps hs xs) (some (ys,ts))) :
    Group route (fromBytes src) tape db steps hs xs ys ts := by
  induction steps generalizing hs ts xs ys with
  | nil =>
    cases hs with
    | nil =>
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj (done ev))
      exact .nil
    | cons => cases done ev
  | cons step steps ih =>
    cases hs with
    | nil => cases done ev
    | cons h hs =>
      rw [group] at ev
      obtain ⟨⟨mid,t⟩,p,next⟩ := split ev
      obtain ⟨_ | ⟨zs,us⟩,q,last⟩ := split next
      · cases done last
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj (done last))
      exact .cons (across p) (ih q)

theorem many {steps : List (Stripe R H)} {hs ts : List H} {input output : List (List R)}
    (ev : Accepted route (fromBytes src) tape db (batch steps hs input) (some (output,ts))) :
    Groups route (fromBytes src) tape db steps hs input output ts := by
  induction input generalizing hs ts output with
  | nil =>
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj (done ev))
    exact .nil
  | cons xs more ih =>
    rw [batch] at ev
    obtain ⟨_ | ⟨ys,us⟩,p,next⟩ := split ev
    · cases done next
    obtain ⟨_ | ⟨zs,vs⟩,q,last⟩ := split next
    · cases done last
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj (done last))
    exact .cons (one p) (ih q)

/-- Record a single trace on the original history. -/
structure Observed (s : Session src tape) (b : Fin 5) (steps : List (Stripe R H))
    (hs : List H) (input output : List (List R)) (ts : List H) where
  us : List ℕ
  trace : List (Edge × ℕ)
  accepted : play (batch steps hs input) us = some (some (output,ts),trace)
  checked : ∀ p ∈ trace, Answer s b p.1 p.2

theorem restrict {steps : List (Stripe R H)} {hs ts : List H} {input output : List (List R)}
    (ev : Observed s b steps hs input output ts)
    (keep : OrdinaryCalls.Keeps tape db) (sub : db ⊆ tape)
    (fn : Functional tape) (clean : ¬ AuthenticatedGraph.Alias tape) :
    Groups route (fromBytes src) tape db steps hs input output ts :=
  many (path ev.accepted ev.checked fn clean keep sub)

theorem reported {g : Graph A} {a : A} {us : List ℕ} {trace : List (Edge × ℕ)}
    (ev : play g us = some (a,trace)) : trace.map Prod.snd = us := by
  induction g generalizing us trace with
  | finish x =>
    cases us <;> simp only [play,Option.some.injEq,Prod.mk.injEq,reduceCtorEq] at ev
    rw [← ev.2]
    rfl
  | ask e k ih =>
    cases us with
    | nil => cases ev
    | cons h t =>
      simp only [play,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def] at ev
      obtain ⟨⟨y,tail⟩,hp,he⟩ := ev
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj he)
      exact congrArg (List.cons h) (ih h hp)

theorem noExtension {g : Graph A} {a : A} {us : List ℕ} {trace : List (Edge × ℕ)}
    (ev : play g us = some (a,trace)) (w : ℕ) (ws : List ℕ) :
    play g (us ++ w::ws) = none := by
  induction g generalizing us trace with
  | finish x =>
    cases us <;> simp [play] at ev ⊢
  | ask e k ih =>
    cases us with
    | nil => cases ev
    | cons h t =>
      simp only [play,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def] at ev
      obtain ⟨⟨y,tail⟩,hp,he⟩ := ev
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj he)
      simp [play,ih h hp]

end
end ArchiveReplay
