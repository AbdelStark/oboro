import SelectedEntry

/-! Account for the entry and the actual sharing of rows across the session. -/
namespace SessionSchedule
open FieldStream (Tape)
open CallOrder (Batch Request)
open ReceiptSchedule (native receipt Plan)
open PanelSchedule (panels prepare rows context anchor claims)
noncomputable section
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

abbrev Tile := Fin 336

/-- Slot zero is prepared at entry and again for the other projections. -/
def owner (i : Tile) : Fin 130 :=
  let s := RegistryStream.role i
  let j := if s%7 ≤ 2 then 0 else if s%7 = 3 then 1 else if s%7 ≤ 5 then 2 else 3
  ⟨if i.val = 0 then 0 else if s = 224 then 129 else 1 + 4*(s/7) + j, by
    have cap : s < 225 := RegistryStream.roleBound i
    unfold j
    split_ifs <;> omega⟩

def walk (i : Tile) : Fin 2 := if i.val = 0 then 0 else 1

inductive Job where
  | groups (w : Fin 2)
  | cache (o : Fin 130)
  | tile (i : Tile)
  deriving DecidableEq

abbrev Mark := Job × Request

def tag (j : Job) (xs : Tape) : List Mark := xs.map (j,·)

def used (i : Tile) (x : Mark) :=
  decide (x.1 = .groups (walk i) ∨ x.1 = .cache (owner i) ∨ x.1 = .tile i)

def matchesVisits (i : Tile) (g r b : Tape) (xs : List Mark) :=
  decide (xs.filter (used i) =
    tag (.groups (walk i)) g ++ tag (.cache (owner i)) r ++ tag (.tile i) b)

theorem present {i : Tile} {g r b : Tape} {xs : List Mark}
    (pass : matchesVisits i g r b xs = true) :
    (g ++ r ++ b).Sublist (xs.map Prod.snd) := by
  have eq := congrArg (List.map Prod.snd) (of_decide_eq_true pass)
  have cut := (List.filter_sublist (p := used i) (l := xs)).map Prod.snd
  rw [eq] at cut
  simpa [tag,List.map_map,Function.comp_def] using cut

def groups (p : Plan) := prepare p.d p.request 0 (panels p.cohorts)
def cache (p : Plan) := (panels p.cohorts).flatMap rows

def body (p : Plan) : Tape :=
  let ps := panels p.cohorts
  [anchor p.d] ++ ps.map (context p.d) ++ ps.map claims ++ p.start ++
    p.cohorts.flatMap PanelSchedule.Cohort.after ++ p.beforeFrames ++
    ps.map claims ++ p.runs.flatMap ReceiptSchedule.emit

theorem splitTape (p : Plan) :
    ReceiptSchedule.expected p .shared = cache p ++ groups p ++ body p := by
  simp only [ReceiptSchedule.expected,PanelSchedule.front,cache,groups,body,List.append_assoc]

structure Book where
  bill : PaidSelection.Bill
  prep : Fin 2 → Tape
  data : Fin 130 → Tape

def operations (s : Book) :=
  (List.finRange 2).flatMap (fun w => tag (.groups w) (s.prep w)) ++
  (List.finRange 130).flatMap (fun o => tag (.cache o) (s.data o)) ++
  (List.finRange 336).flatMap (fun i => tag (.tile i) (body (s.bill.plans i)))

structure Paid (s : Book) (setup : Tape) (v : Batch) (xs : List Mark) : Prop where
  first : (PaidSelection.upfront s.bill).Subperm setup
  sub : (xs.map Prod.snd).Sublist (native v)
  balance : xs.Perm (operations s)
  prepSize : ∀ w, (s.prep w).length = 320
  rowSize : ∀ o, (s.data o).length = 5115
  grouped : ∀ i, groups (s.bill.plans i) = s.prep (walk i)
  shared : ∀ i, cache (s.bill.plans i) = s.data (owner i)
  full : ∀ i, (panels (s.bill.plans i).cohorts).length = 160
  order : ∀ i, matchesVisits i (s.prep (walk i)) (s.data (owner i))
    (body (s.bill.plans i)) xs = true

variable {s : Book} {setup : Tape} {v : Batch} {xs : List Mark}

theorem seen (ok : Paid s setup v xs) (i : Tile) :
    (groups (s.bill.plans i) ++ cache (s.bill.plans i) ++ body (s.bill.plans i)).Sublist
      (xs.map Prod.snd) := by
  rw [ok.grouped,ok.shared]
  exact present (ok.order i)

theorem covered (ok : Paid s setup v xs) (i : Tile) :
    (receipt (s.bill.plans i)).Subperm (xs.map Prod.snd) := by
  have eq := ReceiptSchedule.account _ .shared (ok.full i)
  rw [splitTape] at eq
  have swapped := (show (cache (s.bill.plans i) ++ groups (s.bill.plans i)).Perm
      (groups (s.bill.plans i) ++ cache (s.bill.plans i)) from List.perm_append_comm).append_right
    (body (s.bill.plans i))
  exact (List.sublist_append_left ..).subperm.trans
    ((eq.symm.trans swapped).subperm.trans (seen ok i).subperm)

private theorem flatSize {α β : Type} (f : α → List β) (n : ℕ)
    (len : ∀ i, (f i).length = n) (is : List α) :
    (is.flatMap f).length = is.length*n := by
  induction is with
  | nil => simp
  | cons i is ih =>
    rw [List.flatMap_cons,List.length_append,ih,len,List.length_cons,Nat.succ_mul,add_comm]

theorem charge (ok : Paid s setup v xs) :
    xs.length + 1053050 = (PaidSelection.localCalls s.bill).length ∧
    xs.length + 1160570 =
      ((List.finRange 336).flatMap fun i => ReceiptSchedule.expected (s.bill.plans i) .shared).length ∧
    xs.length ≤ (native v).length := by
  have g := flatSize (fun w => tag (.groups w) (s.prep w)) 320
    (by intro w; simp only [tag,List.length_map,ok.prepSize]) (List.finRange 2)
  have r := flatSize (fun o => tag (.cache o) (s.data o)) 5115
    (by intro o; simp only [tag,List.length_map,ok.rowSize]) (List.finRange 130)
  have actual := ok.balance.length_eq
  rw [operations,List.length_append,List.length_append,g,r,List.length_finRange,
    List.length_finRange] at actual
  have more (is : List Tile) :
      let n := (is.flatMap fun i => tag (.tile i) (body (s.bill.plans i))).length
      n + is.length*5115 = (is.flatMap fun i => receipt (s.bill.plans i)).length ∧
      n + is.length*5435 =
        (is.flatMap fun i => ReceiptSchedule.expected (s.bill.plans i) .shared).length := by
    induction is with
    | nil => exact ⟨rfl,rfl⟩
    | cons i is ih =>
      have h := (ReceiptSchedule.account _ .shared (ok.full i)).length_eq
      rw [List.length_append,ReceiptSchedule.charges _ _ (ok.full i),ReceiptSchedule.cost] at h
      have p := congrArg List.length (splitTape (s.bill.plans i))
      rw [List.length_append,List.length_append,ok.grouped,ok.shared,ok.rowSize,ok.prepSize] at p
      simp only [List.flatMap_cons,List.length_append,List.length_cons,tag,List.length_map] at ih ⊢
      omega
  have all := more (List.finRange 336)
  simp only [List.length_finRange] at all
  have len := ok.sub.length_le
  rw [List.length_map] at len
  unfold PaidSelection.localCalls
  omega

end
end SessionSchedule
