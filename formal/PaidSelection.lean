import ReceiptSchedule

/-! Drop unneeded native calls without moving or deleting any adapter visit. -/
namespace PaidSelection
open FieldStream (Block Tape)
open CallOrder (Batch Visit Request bins bucket sequence)
open ReceiptSchedule (Mark select native Plan receipt cost)
open PanelSchedule (Route panels)
noncomputable section
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

def body (xs : List Visit) : Tape := (xs.filter fun x => x.1.isSome).map Prod.snd

theorem keep {ys : Tape} {xs : List Visit} (hit : ys.Sublist (body xs)) :
    ∃ zs, zs.Sublist xs ∧ bucket none zs = bucket none xs ∧ body zs = ys := by
  induction xs generalizing ys with
  | nil =>
    simp [body] at hit
    exact ⟨[],List.Sublist.refl _,rfl,hit.symm⟩
  | cons x xs ih =>
    obtain ⟨k,t⟩ := x
    cases k with
    | none =>
      have reduced : body ((none,t)::xs) = body xs := by simp [body]
      rw [reduced] at hit
      obtain ⟨zs,sub,pin,ok⟩ := ih hit
      refine ⟨(none,t)::zs,sub.cons_cons _,?_,?_⟩
      · simp [bucket] at pin ⊢
        exact pin
      · simpa [body] using ok
    | some i =>
      have step : body ((some i,t)::xs) = t::body xs := by simp [body]
      rw [step] at hit
      cases hit with
      | cons _ rest =>
        obtain ⟨zs,sub,pin,ok⟩ := ih rest
        refine ⟨zs,sub.cons _,?_,ok⟩
        simpa [bucket] using pin
      | cons_cons _ rest =>
        obtain ⟨zs,sub,pin,ok⟩ := ih rest
        refine ⟨(some i,t)::zs,sub.cons_cons _,?_,?_⟩
        · simpa [bucket] using pin
        · simp [body] at ok ⊢
          exact ok

structure Bill where
  setup : Tape
  roots : Fin 336 → Tape
  plans : Fin 336 → Plan
  routes : Fin 336 → Route

def upfront (b : Bill) := b.setup ++ (List.finRange 336).flatMap b.roots

def localCalls (b : Bill) := (List.finRange 336).flatMap fun i => receipt (b.plans i)

structure Paid (b : Bill) (setup : Tape) (v : Batch) (marks : List Mark) : Prop where
  first : (upfront b).Subperm setup
  tag : (marks.map Prod.snd).Sublist (native v)
  full : ∀ i, (panels (b.plans i).cohorts).length = 160
  order : ∀ i, ReceiptSchedule.check (b.plans i) (b.routes i) (select marks i) = true

variable {b : Bill} {setup : Tape} {v : Batch} {marks : List Mark}

def overhead (b : Bill) := ((List.finRange 336).map fun i => cost (b.routes i)).sum

theorem charge (paid : Paid b setup v marks) :
    (localCalls b).Subperm (native v) ∧
    (localCalls b).length + overhead b ≤ (native v).length := by
  have count (is : List (Fin 336)) :
      (is.flatMap (fun i => receipt (b.plans i))).Subperm (is.flatMap (select marks)) ∧
      (is.flatMap (fun i => receipt (b.plans i))).length +
        (is.map fun i => cost (b.routes i)).sum = (is.flatMap (select marks)).length := by
    induction is with
    | nil => exact ⟨List.Subperm.refl _,rfl⟩
    | cons i is ih =>
      have hit : select marks i = ReceiptSchedule.expected (b.plans i) (b.routes i) :=
        of_decide_eq_true (paid.order i)
      have same := ReceiptSchedule.account (b.plans i) (b.routes i) (paid.full i)
      have billed := (List.sublist_append_left ..).subperm.trans same.symm.subperm
      have len := same.length_eq
      rw [List.length_append,ReceiptSchedule.charges _ _ (paid.full i)] at len
      rw [List.flatMap_cons,List.flatMap_cons,hit]
      refine ⟨billed.append ih.1,?_⟩
      rw [List.length_append,List.length_append,len,List.map_cons,List.sum_cons,← ih.2]
      omega
  have cut := (ReceiptSchedule.distinct (List.nodup_finRange _) marks).trans paid.tag.subperm
  have all := count (List.finRange 336)
  exact ⟨all.1.trans cut,all.2.le.trans cut.length_le⟩

structure Chosen (b : Bill) (setup : Tape) (v : Batch) (base : Tape) (w : Batch) : Prop where
  before : base.Sublist setup
  booked : base.Perm (upfront b)
  steps : w.steps.Sublist v.steps
  status : w.accepted = v.accepted
  pins : (bins w).pins = (bins v).pins
  billed : (native w).Perm (localCalls b)

theorem choose (paid : Paid b setup v marks) :
    ∃ base w, Chosen b setup v base w := by
  obtain ⟨base,paidSetup,sub⟩ := paid.first
  obtain ⟨n,eq,has⟩ := (charge paid).1
  obtain ⟨steps,ordered,pins,same⟩ := keep (xs := v.steps) has
  rw [← same] at eq
  exact ⟨base,⟨v.accepted,steps⟩,sub,paidSetup,ordered,rfl,pins,eq⟩

def check (up localBill setup : Tape) (v : Batch) (base : Tape) (w : Batch) :=
  decide (base.Sublist setup) && base.isPerm up &&
    decide (w.steps.Sublist v.steps) && decide (w.accepted = v.accepted) &&
    decide ((bins w).pins = (bins v).pins) && (native w).isPerm localBill

theorem checked {base : Tape} {w : Batch} :
    check (upfront b) (localCalls b) setup v base w = true ↔ Chosen b setup v base w := by
  simp only [check,Bool.and_eq_true,decide_eq_true_eq,List.isPerm_iff]
  constructor
  · rintro ⟨⟨⟨⟨⟨before,booked⟩,steps⟩,status⟩,pins⟩,billed⟩
    exact ⟨before,booked,steps,status,pins,billed⟩
  · intro c
    exact ⟨⟨⟨⟨⟨c.before,c.booked⟩,c.steps⟩,c.status⟩,c.pins⟩,c.billed⟩

theorem earlier {base : Tape} {w : Batch} (c : Chosen b setup v base w)
    (vs : List Batch) : (base ++ sequence w).Sublist (CallOrder.trace setup (vs ++ [v])) := by
  simp only [CallOrder.trace,List.map_append,List.map_singleton,List.flatten_append,
    List.flatten_cons,List.flatten_nil,List.append_nil]
  exact c.before.append ((c.steps.map Prod.snd).trans (List.sublist_append_right ..))

end
end PaidSelection
