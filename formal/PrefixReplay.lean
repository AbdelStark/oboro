import PrefixEvents

/-! A byte prefix supplies each context/claims pair, its fixed cohort size,
and the exact state immediately before the first mixing question. -/
namespace PrefixReplay
open PrefixStream (Item Op)
open PrefixEvents (item one)
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (key log fits)
open JointInputs (Request History)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {l t : Tape} {h last : Block} {n : ℕ} {rs : List PrefixStream.Request}

def request (r : PrefixStream.Request) : Request := ⟨key r.1,key r.2.1,r.2.2⟩

theorem parsed (is : List Item) (room : fits l)
    (ok : PrefixStream.parse is h n l = some (rs,last,t)) :
    ∃ front : Tape, l = front ++ t ∧
      JointPrefix.parse (is.map item) (digest h) n (log front) =
        some (rs.map request,digest last) := by
  induction is generalizing l h n rs with
  | nil =>
    rw [PrefixStream.parse] at ok
    cases ok
    exact ⟨[],rfl,rfl⟩
  | cons op todo ih =>
    cases op with
    | single k =>
      match l with
      | [] => contradiction
      | (x,v)::s =>
        rw [PrefixStream.parse] at ok
        split at ok
        next valid =>
          obtain ⟨front,eq,parse⟩ := ih (fun z hz => room z (List.mem_cons_of_mem _ hz)) ok
          have good := one (room (x,v) List.mem_cons_self) valid
          refine ⟨(x,v)::front,by rw [eq];rfl,?_⟩
          rw [List.map_cons,item,log,List.map_cons,JointPrefix.parse,ite_eq_left good]
          exact parse
        next => contradiction
    | pair count =>
      match l with
      | [] | [_] => simp [PrefixStream.parse] at ok
      | (x,v)::(y,u)::s =>
        rw [PrefixStream.parse] at ok
        split at ok
        next valid =>
          simp only [bind,Option.bind_eq_some_iff,pure,Option.some.injEq,Prod.mk.injEq] at ok
          obtain ⟨⟨more,w,r⟩,left,rfl,rfl,rfl⟩ := ok
          obtain ⟨a,b⟩ := Bool.and_eq_true_iff.mp valid
          have first := one (room (x,v) List.mem_cons_self) a
          have second := one (room (y,u) (List.mem_cons_of_mem _ List.mem_cons_self)) b
          obtain ⟨front,eq,parse⟩ := ih (fun z hz => room z
            (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hz))) left
          refine ⟨(x,v)::(y,u)::front,by rw [eq];rfl,?_⟩
          rw [List.map_cons,item,log,List.map_cons,List.map_cons,JointPrefix.parse,
            ite_eq_left ⟨first,second⟩]
          rw [log] at parse
          rw [parse]
          rfl
        next => contradiction

theorem checked (room : fits l) (ok : PrefixStream.read l = some (rs,last,t)) :
    ∃ front : Tape, l = front ++ t ∧ front.length = 331 ∧
      JointPrefix.check (log front) = some (rs.map request,digest last) ∧
      rs.length = 160 ∧ ((rs.map request).map Request.count).sum = 5115 := by
  obtain ⟨v,s,rfl,go⟩ := PrefixStream.start ok
  obtain ⟨front,eq,parse⟩ := parsed PrefixStream.schedule
    (fun z hz => room z (List.mem_cons_of_mem _ hz)) go
  rw [PrefixEvents.schedule] at parse
  let first := (PrefixStream.initial,v)::front
  have head : JointPrefix.check (log first) = some (rs.map request,digest last) := by
    rw [show log first = (key PrefixStream.initial,digest v)::log front from rfl,
      JointPrefix.check,ite_eq_left PrefixEvents.initial]
    exact parse
  obtain ⟨len,_,count,total,_⟩ := JointPrefix.entry (fun _ => digest last) (List.Subset.refl _) head
  simp only [log,List.length_map] at len count
  exact ⟨first,by rw [eq];rfl,len,head,count,total⟩

end
end PrefixReplay
