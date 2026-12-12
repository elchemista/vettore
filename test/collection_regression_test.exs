defmodule Vettore.CollectionRegressionTest do
  use ExUnit.Case, async: true

  alias Vettore.{Embedding, Nifs, Result}
  alias Vettore.Search.Candidates

  test "unrelated monitor messages leave the collection open and reads bypass its owner" do
    {:ok, collection} = Vettore.new(dimensions: 1, metric: :l2)
    owner = collection.store_state.owner
    send(owner, {:DOWN, make_ref(), :process, self(), :normal})
    :ok = Vettore.put(collection, %{id: "a", vector: [1.0]})
    :ok = :sys.suspend(owner)

    try do
      reader = Task.async(fn -> Vettore.search(collection, [0.0]) end)
      assert {:ok, [%Result{id: "a", distance: 1.0}]} = Task.await(reader, 1_000)
    after
      :sys.resume(owner)
      Vettore.close(collection)
    end
  end

  test "a compatibility collection lives as long as its database, including after a task exits" do
    db = Vettore.new()

    creator = Task.async(fn -> Vettore.create_collection(db, "docs", 1, :l2) end)
    monitor = Process.monitor(creator.pid)
    assert {:ok, "docs"} = Task.await(creator)
    assert_receive {:DOWN, ^monitor, :process, _, _}

    assert {:ok, "a"} = Vettore.insert(db, "docs", %Embedding{id: "a", vector: [1.0]})
    assert {:ok, [{"a", 1.0}]} = Vettore.similarity_search(db, "docs", [1.0])
    assert {:error, :collection_already_exists} = Vettore.create_collection(db, "docs", 1, :l2)
    assert :ok = Vettore.close(db)
  end

  @tag :tmp_dir
  test "retained handles release native vectors when a creator or snapshot loader exits", %{
    tmp_dir: dir
  } do
    for {index, search} <- [flat: &Nifs.flat_search/3, hnsw: &Nifs.hnsw_search/3] do
      path = Path.join(dir, "#{index}.ets")

      original =
        Task.async(fn ->
          {:ok, collection} = Vettore.new(dimensions: 1, index: index, metric: :l2)
          :ok = Vettore.put(collection, %{id: "a", vector: [1.0]})
          :ok = Vettore.snapshot(collection, path)
          collection
        end)
        |> Task.await()

      {:ok, loaded} = Task.async(fn -> Vettore.load_snapshot(path) end) |> Task.await()

      for collection <- [original, loaded] do
        ref = Process.monitor(collection.store_state.owner)
        assert_receive {:DOWN, ^ref, :process, _, _}, 1_000
        assert {:error, :closed} = Vettore.get(collection, "a")
        assert {:ok, []} = search.(collection.index_state, [0.0], 1)
      end
    end
  end

  test "ETS projects just the candidate fields and restores values and tokens for reranking" do
    for compressed <- [true, false] do
      {:ok, collection} = Vettore.new(dimensions: 2, metric: :l2, compressed: compressed)

      :ok =
        Vettore.put(collection, %{
          id: "doc",
          value: "text",
          metadata: %{kind: :article},
          vector: [0.0, 1.0],
          vectors: [[1.0, 0.0]]
        })

      assert {:ok, {[dense], revisions}} = Candidates.load(collection)

      assert dense == %Embedding{
               id: "doc",
               vector: [0.0, 1.0],
               binary_vector: dense.binary_vector
             }

      assert is_list(dense.binary_vector)
      assert revisions["doc"] > 0

      for search <- [&Vettore.quantized_search/3, &Vettore.funnel_search/3] do
        assert {:ok, [%Result{value: "text", metadata: %{kind: :article}, distance: distance}]} =
                 search.(collection, [0.0, 1.0], limit: 1)

        assert distance == 0.0
      end

      assert {:ok, [%Result{value: "text", metadata: %{kind: :article}, score: 1.0}]} =
               Vettore.hybrid_search(collection, [0.0, 1.0],
                 generators: [:quantized, :search, :funnel],
                 rerank: {:multi_vector, [[1.0, 0.0]], metric: :inner_product}
               )

      :ok = Vettore.upsert(collection, %{id: "doc", vector: [1.0, 0.0]})

      assert {:ok, []} =
               Candidates.materialize(collection, [dense, %Embedding{id: "new"}], revisions)

      :ok = Vettore.close(collection)
      assert {:error, :closed} = Candidates.load(collection)
      assert {:error, :closed} = Candidates.materialize(collection, [dense], revisions)
    end
  end

  @tag :tmp_dir
  test "switching index types resets only inherited snapshot options", %{tmp_dir: dir} do
    for {from, options, to, override} <- [
          {:flat, [gpu: false], :hnsw, [ef_search: 123]},
          {:hnsw, [ef_search: 123], :flat, [gpu: false]}
        ] do
      path = Path.join(dir, "#{from}.ets")
      {:ok, collection} = Vettore.new(dimensions: 1, index: from, index_options: options)
      :ok = Vettore.put(collection, %{id: "a", vector: [1.0]})
      :ok = Vettore.snapshot(collection, path)

      assert {:ok, same} = Vettore.load_snapshot(path, index: from)
      assert same.index_options == options
      assert {:ok, changed} = Vettore.load_snapshot(path, index: to)
      assert changed.index_options == []
      assert {:ok, [%Result{id: "a"}]} = Vettore.search(changed, [1.0])
      assert {:ok, custom} = Vettore.load_snapshot(path, index: to, index_options: override)
      assert custom.index_options == override
      assert {:error, _} = Vettore.load_snapshot(path, index: to, index_options: options)
    end
  end
end
