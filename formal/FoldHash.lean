import IndexHash
import FoldInputs

/-! Generate weights in the order of the unique columns. The
unreduced index sequence is retained for the opening reader. -/
namespace FoldHash
open FieldStream (put Block Tape)
open QueryStream (Hash replay)
open CallPair
open FoldInputs (Rows)
open FoldStream (plan Step)
section
set_option maxHeartbeats 950000
set_option maxRecDepth 8192

variable {hash : Hash} {count i n k fuel : Nat} {xs : List ByteArray} {rs : Rows}
    {prev last root sym : Block} {log rest : Tape} {m : Fin 3}

def weights (hash : Hash) : Nat → Nat → Source (List ByteArray)
  | 0,_ => CallPair.nil []
  | n+1,i => pair List.cons (take hash "pcs-interlevel-rlc".toUTF8 (put 8 i))
      (weights hash n (i+1))

theorem weighted (ok : weights hash count i fuel prev n = some (xs,last,k,log)) :
    xs.length = count := by
  induction count generalizing i fuel prev n xs log with
  | zero => cases ok; rfl
  | succ count ih =>
    rw [weights] at ok
    simp only [pair,bind,Option.bind_eq_some_iff] at ok
    obtain ⟨_,_,⟨ys,w,j,u⟩,more,eq⟩ := ok
    cases eq
    exact congrArg Nat.succ (ih more)

theorem batch (len : xs.length = count) :
    Agrees hash (weights hash count i) xs (FoldStream.batch xs i) := by
  subst count
  induction xs generalizing i with
  | nil => exact empty _ _
  | cons x xs ih =>
    exact linked (taken ..) (ih (i := i+1)) List.cons fun _ _ h => List.cons.inj h

def rounds (hash : Hash) : List ByteArray → Nat → Source Rows
  | [],_ => CallPair.nil []
  | a::as_,i => before (send hash "pcs-interlevel-round".toUTF8 (put 4 i) a)
      (pair (fun x ys => (a,x)::ys)
        (take hash "pcs-interlevel-sumcheck".toUTF8 (put 4 i))
        (rounds hash as_ (i+1)))

theorem messages (ok : rounds hash xs i fuel prev n = some (rs,last,k,log)) :
    rs.map Prod.fst = xs := by
  induction xs generalizing i fuel prev n rs log with
  | nil => cases ok; rfl
  | cons a xs ih =>
    rw [rounds] at ok
    simp only [before,pair,bind,Option.bind_eq_some_iff] at ok
    obtain ⟨_,_,⟨ys,w,j,u⟩,⟨_,_,⟨zs,_,_,_⟩,more,eq⟩,eq'⟩ := ok
    cases eq
    cases eq'
    exact congrArg (List.cons a) (ih more)

theorem ordered (same : rs.map Prod.fst = xs) :
    Agrees hash (rounds hash xs i) rs (FoldStream.rounds rs i) := by
  subst xs
  induction rs generalizing i with
  | nil => exact empty _ _
  | cons ab rs ih =>
    obtain ⟨a,x⟩ := ab
    exact leading (sent ..) (linked (taken _ _ _ x) (ih (i := i+1))
      (fun z ys => (a,z)::ys) fun _ _ h =>
        ⟨(Prod.mk.inj (List.cons.inj h).1).2,(List.cons.inj h).2⟩)

def stage (hash : Hash) (sym : Block) (count : Nat) (vals : List ByteArray) :
    Source (List ByteArray × Rows) :=
  before (send hash "pcs-interlevel-symbols".toUTF8 .empty sym.val)
    (pair Prod.mk (weights hash count 0) (rounds hash vals 0))

def read (sym : Block) (ws : List ByteArray) (rs : Rows) : Reader :=
  chain (ProductStream.absorb "pcs-interlevel-symbols".toUTF8 .empty sym.val)
    (chain (FoldStream.batch ws 0) (FoldStream.rounds rs 0))

variable {vals : List ByteArray}

theorem agrees (len : xs.length = count) (eq : rs.map Prod.fst = vals) :
    Agrees hash (stage hash sym count vals) (xs,rs) (read sym xs rs) :=
  leading (sent ..) (linked (batch len) (ordered eq) Prod.mk fun _ _ h => Prod.mk.inj h)

theorem staged (ok : stage hash sym count vals fuel prev n = some ((xs,rs),last,k,log)) :
    xs.length = count ∧ rs.map Prod.fst = vals ∧ log.length ≤ fuel ∧
    n+log.length = k ∧ replay hash log = true ∧
    ∀ suffix, read sym xs rs prev n (log++suffix) = some (last,k,suffix) := by
  have shape : xs.length = count ∧ rs.map Prod.fst = vals := by
    simp only [stage,before,pair,bind,Option.bind_eq_some_iff] at ok
    obtain ⟨_,_,⟨ys,w,j,u⟩,⟨⟨ws,_,_,_⟩,first,⟨ss,_,_,_⟩,second,eq⟩,eq'⟩ := ok
    cases eq
    cases eq'
    exact ⟨weighted first,messages second⟩
  exact ⟨shape.1,shape.2,(agrees shape.1 shape.2).generated ok⟩

def issue (hash : Hash) (m : Fin 3) (root sym : Block) (vals : List ByteArray) :
    Source (Step × List Nat) := fun fuel prev n => do
  guard (vals.length = 4 ∧ vals.all (fun v => v.size == 192))
  let (ys,u,i,a) ← IndexHash.issue hash m.castSucc root fuel prev n
  let ((ws,rs),w,j,b) ← stage hash sym (plan ys).length vals (fuel-a.length) u i
  return ((⟨root,sym,ws,rs⟩,ys),w,j,a++b)

variable {s : Step} {ys : List Nat}

theorem generated (ok : issue hash m root sym vals fuel prev n =
    some ((s,ys),last,k,log)) :
    s.root = root ∧ s.symbols = sym ∧ s.rows.map Prod.fst = vals ∧
    (∀ v ∈ vals, v.size = 192) ∧ log.length ≤ fuel ∧ n+log.length = k ∧
    replay hash log = true ∧
    ∀ suffix, DrawStream.level m s prev n (log++suffix) = some (ys,last,k,suffix) := by
  simp only [issue,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨⟩,valid,⟨js,u,i,a⟩,first,⟨⟨ws,rs⟩,v,j,b⟩,second,eq⟩ := ok
  cases eq
  dsimp only at second ⊢
  simp [guard,List.all_eq_true] at valid
  obtain ⟨_,cap,count,_,seen,index⟩ := IndexHash.generated first
  obtain ⟨len,rows,space,used,played,more⟩ := staged second
  have four : rs.length = 4 := by rw [← List.length_map (f := Prod.fst),rows,valid.1]
  refine ⟨rfl,rfl,rows,valid.2,by rw [List.length_append]; omega,
    by rw [List.length_append]; omega,?_,?_⟩
  · rw [QueryStream.appended,seen,played]; rfl
  · intro suffix
    have read_ := more suffix
    simp only [read,chain,bind,Option.bind_eq_some_iff] at read_
    obtain ⟨⟨w,r,t⟩,a_,⟨x,z,l⟩,b_,c_⟩ := read_
    rw [List.append_assoc]
    simp only [DrawStream.level,bind,Option.bind_eq_some_iff]
    exact ⟨_,index _,(),by simp [guard,len,four],_,a_,_,b_,_,c_,rfl⟩

theorem recovered (ok : DrawStream.level m s prev n log = some (ys,last,k,rest))
    (valid : ∀ v ∈ s.rows.map Prod.fst, v.size = 192)
    (seen : replay hash log = true) (room : k ≤ n+fuel) :
    ∃ t, log = t ++ rest ∧ issue hash m s.root s.symbols (s.rows.map Prod.fst) fuel prev n =
      some ((s,ys),last,k,t) := by
  simp only [DrawStream.level,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨js,h,i,t⟩,draw,⟨⟩,shape,⟨v,j,l⟩,sent_,⟨w,p,r⟩,batch_,out,rounds_,eq⟩ := ok
  cases eq
  dsimp only at sent_ batch_ rounds_
  simp [guard] at shape
  have more : read s.symbols s.weights s.rows h i t = some (last,k,rest) := by
    simp only [read,chain,bind,Option.bind_eq_some_iff]
    exact ⟨_,sent_,_,batch_,rounds_⟩
  have link := agrees (hash := hash) (sym := s.symbols) shape.1
    (rfl : s.rows.map Prod.fst = s.rows.map Prod.fst)
  obtain ⟨a,rfl,idx⟩ := IndexHash.recovered draw seen (Nat.le_trans (link.monotone more) room)
  obtain ⟨_,cap,count,_,_,_⟩ := IndexHash.generated idx
  rw [QueryStream.appended,Bool.and_eq_true] at seen
  obtain ⟨b,rfl,produced⟩ := link.recovered (fuel := fuel-a.length) more seen.2 (by omega)
  refine ⟨a++b,(List.append_assoc ..).symm,?_⟩
  simp only [issue,bind,Option.bind_eq_some_iff]
  exact ⟨(),by simpa [guard,shape.2,List.all_eq_true] using valid,_,idx,_,produced,rfl⟩

end
end FoldHash
