defmodule Vettore.Collection do
  @moduledoc """
  Collection module for managing vector embeddings.

  This module provides functions for creating, managing, and querying vector collections.
  """

  alias Vettore.{Compute, Distance, Embedding, Identifier, Index, Nifs, Result}
  alias Vettore.Search.Candidates
  alias Vettore.Store.ETS

  @type t :: %__MODULE__{
          name: atom() | String.t(),
          dimensions: pos_integer(),
          metric: atom(),
          normalize: atom(),
          score: atom(),
          store_mod: module(),
          store_state: term(),
          index_mod: module(),
          index_state: term(),
          index: atom(),
          index_options: keyword(),
          compressed: boolean(),
          revision: pos_integer() | nil
        }
  @type embedding_input :: Embedding.t() | map()
  @type hybrid_generator ::
          :funnel
          | :quantized
          | :search
          | :hnsw
          | {:funnel | :quantized | :search | :hnsw, keyword()}
  @type hybrid_rerank ::
          :exact | {:multi_vector, [[number()]]} | {:multi_vector, [[number()]], keyword()}

  defstruct [
    :name,
    :dimensions,
    :metric,
    :normalize,
    :score,
    :store_mod,
    :store_state,
    :index_mod,
    :index_state,
    :index,
    :index_options,
    :compressed,
    :revision
  ]

  @metrics ~w(l2 l2_squared cosine inner_product negative_inner_product manhattan chebyshev hamming jaccard)a
  @normalizations ~w(none l2 zscore minmax)a
  @score_modes ~w(raw similarity)a
  @snapshot_version 2
  @new_option_keys ~w(name dimensions metric normalize store index index_options score compressed)a
  @snapshot_override_keys ~w(name index index_options score store)a
  @search_option_keys ~w(limit filter)a
  @funnel_option_keys ~w(limit candidates stages dimensions)a
  @quantized_option_keys ~w(limit candidates)a
  @multi_vector_option_keys ~w(limit metric)a
  @hybrid_option_keys ~w(limit generators rerank)a
  @max_nif_usize 4_294_967_295
  @max_candidate_count 1_000_000
  @f32_max 3.402_823_466_385_288_6e38
  @multi_vector_error_reasons %{
    "metric overflow" => :metric_overflow,
    "score overflow" => :score_overflow,
    "dimension mismatch" => :dimension_mismatch,
    "vector contains a non-finite value" => :invalid_multi_vector
  }
  @store_callbacks [
    new: 1,
    put: 2,
    put_many: 2,
    get: 2,
    delete: 2,
    all: 1,
    snapshot: 2,
    load_snapshot: 1
  ]
  @index_callbacks [new: 2, put: 2, put_many: 2, delete: 2, search: 3]

  @doc false
  @spec new(keyword()) :: {:ok, t()} | {:error, term()}
  def new(opts) when is_list(opts) do
    with :ok <- validate_options(opts, @new_option_keys) do
      do_new(opts)
    end
  end

  def new(_opts), do: {:error, :invalid_options}

  @spec do_new(keyword()) :: {:ok, t()} | {:error, term()}
  defp do_new(opts) do
    requested_metric = Keyword.get(opts, :metric, :cosine)
    metric = normalize_metric(requested_metric)
    dimensions = Keyword.get(opts, :dimensions)
    normalize = Keyword.get(opts, :normalize, default_normalize(metric))
    store = Keyword.get(opts, :store, :ets)
    index = Keyword.get(opts, :index, if(requested_metric == :hnsw, do: :hnsw, else: :flat))
    index_options = Keyword.get(opts, :index_options, [])
    score = Keyword.get(opts, :score, :similarity)
    compressed = Keyword.get(opts, :compressed, false)

    with :ok <- validate_dimensions(dimensions),
         :ok <- validate_metric(metric),
         :ok <- validate_normalization(normalize),
         :ok <- validate_score_mode(score),
         :ok <- validate_boolean(compressed, :invalid_compressed),
         :ok <- validate_keyword(index_options, :invalid_index_options),
         {:ok, store_mod} <- store_module(store),
         {:ok, index_mod} <- index_module(index),
         {:ok, index_state} <- index_mod.new(metric, index_options),
         {:ok, store_state} <-
           store_mod.new(%{
             snapshot_version: @snapshot_version,
             name: Keyword.get(opts, :name),
             dimensions: dimensions,
             metric: metric,
             normalize: normalize,
             score: score,
             index: index,
             index_options: index_options,
             compressed: compressed
           }),
         :ok <- register_cleanup(store_mod, store_state, index_mod, index_state) do
      {:ok,
       %__MODULE__{
         name: Keyword.get(opts, :name),
         dimensions: dimensions,
         metric: metric,
         normalize: normalize,
         score: score,
         store_mod: store_mod,
         store_state: store_state,
         index_mod: index_mod,
         index_state: index_state,
         index: index,
         index_options: index_options,
         compressed: compressed
       }}
    end
  end

  @doc false
  @spec snapshot(t(), Path.t()) :: :ok | {:error, term()}
  def snapshot(%__MODULE__{} = collection, path) when is_binary(path) do
    with :ok <- ensure_open(collection),
         :ok <- configure_store(collection) do
      collection.store_mod.snapshot(collection.store_state, path)
    end
  end

  def snapshot(_collection, _path), do: {:error, :invalid_snapshot}

  @doc false
  @spec load_snapshot(Path.t(), keyword()) :: {:ok, t()} | {:error, term()}
  def load_snapshot(path, opts \\ [])

  def load_snapshot(path, opts) when is_binary(path) and is_list(opts) do
    with :ok <- validate_snapshot_options(opts),
         {:ok, store_mod} <- store_module(Keyword.get(opts, :store, :ets)),
         {:ok, {store_state, config}} <- store_mod.load_snapshot(path) do
      case restore_and_rebuild(store_mod, store_state, config, opts) do
        {:ok, collection} ->
          {:ok, collection}

        {:error, reason} ->
          close_store(store_mod, store_state)
          {:error, reason}
      end
    end
  end

  def load_snapshot(_path, _opts), do: {:error, :invalid_snapshot}

  @doc false
  @spec put(t(), Embedding.t() | map()) :: :ok | {:error, term()}
  def put(%__MODULE__{} = collection, embedding) do
    with {:ok, embedding} <- prepare_embedding(collection, embedding) do
      put_prepared(collection, embedding)
    end
  end

  @doc false
  @spec upsert(t(), embedding_input()) :: :ok | {:error, term()}
  def upsert(%__MODULE__{store_mod: ETS} = collection, embedding) do
    with {:ok, embedding} <- prepare_embedding(collection, embedding) do
      ETS.upsert_indexed(
        collection.store_state,
        embedding,
        ETS.revision(),
        fn record, revision ->
          collection.index_mod.put(versioned(collection, revision), record)
        end,
        fn id -> collection.index_mod.delete(collection, id) end
      )
    end
  end

  def upsert(%__MODULE__{}, _embedding), do: {:error, :upsert_not_supported}

  @doc false
  @spec put_many(t(), [Embedding.t() | map()]) :: :ok | {:error, term()}
  def put_many(%__MODULE__{} = collection, embeddings) when is_list(embeddings) do
    with {:ok, prepared} <- prepare_embeddings(collection, embeddings) do
      put_many_prepared(collection, prepared)
    end
  end

  def put_many(%__MODULE__{}, _embeddings), do: {:error, :invalid_embeddings}

  @doc false
  @spec get(t(), String.t()) :: {:ok, Embedding.t()} | {:error, term()}
  def get(%__MODULE__{} = collection, id) when is_binary(id) do
    with :ok <- Identifier.validate(id) do
      collection.store_mod.get(collection.store_state, id)
    end
  end

  def get(%__MODULE__{}, _id), do: {:error, :invalid_id}

  @doc false
  @spec delete(t(), String.t()) :: :ok | {:error, term()}
  def delete(%__MODULE__{} = collection, id) when is_binary(id) do
    with :ok <- Identifier.validate(id) do
      delete_id(collection, id)
    end
  end

  def delete(%__MODULE__{}, _id), do: {:error, :invalid_id}

  @doc false
  @spec all(t()) :: {:ok, [Embedding.t()]} | {:error, term()}
  def all(%__MODULE__{} = collection), do: collection.store_mod.all(collection.store_state)

  @doc false
  @spec search(t(), [number()], keyword()) :: {:ok, [Vettore.Result.t()]} | {:error, term()}
  def search(collection, query, opts \\ [])

  def search(%__MODULE__{} = collection, query, opts) when is_list(opts) do
    with :ok <- validate_options(opts, @search_option_keys),
         :ok <- Index.validate_filter(opts) do
      Index.consistent_search(collection, fn ->
        collection.index_mod.search(collection, query, opts)
      end)
    end
  end

  def search(%__MODULE__{}, _query, _opts), do: {:error, :invalid_options}

  @doc false
  @spec funnel_search(t(), [number()], keyword()) :: {:ok, [Result.t()]} | {:error, term()}
  def funnel_search(collection, query, opts \\ [])

  def funnel_search(%__MODULE__{} = collection, query, opts) when is_list(opts) do
    with :ok <- validate_options(opts, @funnel_option_keys) do
      do_funnel_search(collection, query, opts)
    end
  end

  def funnel_search(%__MODULE__{}, _query, _opts), do: {:error, :invalid_options}

  @spec do_funnel_search(t(), [number()], keyword()) :: {:ok, [Result.t()]} | {:error, term()}
  defp do_funnel_search(collection, query, opts) do
    limit = Keyword.get(opts, :limit, 10)
    stages = funnel_stages(collection, opts)

    with :ok <- validate_limit(limit),
         candidates = candidate_count(opts, limit),
         :ok <- validate_candidates(candidates, limit),
         :ok <- validate_funnel_stages(stages, collection.dimensions),
         {:ok, query} <- prepare_query(collection, query),
         {:ok, {rows, revisions}} <- Candidates.load(collection),
         {:ok, selected} <- funnel_stage_embeddings(collection, rows, query, stages, candidates),
         {:ok, records} <- Candidates.materialize(collection, selected, revisions) do
      exact_rerank(collection, query, records, limit)
    end
  end

  @doc false
  @spec quantized_search(t(), [number()], keyword()) :: {:ok, [Result.t()]} | {:error, term()}
  def quantized_search(collection, query, opts \\ [])

  def quantized_search(%__MODULE__{} = collection, query, opts) when is_list(opts) do
    with :ok <- validate_options(opts, @quantized_option_keys) do
      do_quantized_search(collection, query, opts)
    end
  end

  def quantized_search(%__MODULE__{}, _query, _opts), do: {:error, :invalid_options}

  @spec do_quantized_search(t(), [number()], keyword()) ::
          {:ok, [Result.t()]} | {:error, term()}
  defp do_quantized_search(collection, query, opts) do
    limit = Keyword.get(opts, :limit, 10)

    with :ok <- validate_limit(limit),
         candidates = candidate_count(opts, limit),
         :ok <- validate_candidates(candidates, limit),
         {:ok, query} <- prepare_query(collection, query),
         {:ok, stage_embeddings} <- quantized_stage_embeddings(collection, query, candidates) do
      exact_rerank(collection, query, stage_embeddings, limit)
    end
  end

  @doc false
  @spec multi_vector_search(t(), [[number()]], keyword()) ::
          {:ok, [Result.t()]} | {:error, term()}
  def multi_vector_search(collection, query_vectors, opts \\ [])

  def multi_vector_search(%__MODULE__{} = collection, query_vectors, opts) when is_list(opts) do
    with :ok <- validate_options(opts, @multi_vector_option_keys) do
      do_multi_vector_search(collection, query_vectors, opts)
    end
  end

  def multi_vector_search(%__MODULE__{}, _query_vectors, _opts),
    do: {:error, :invalid_options}

  @spec do_multi_vector_search(t(), [[number()]], keyword()) ::
          {:ok, [Result.t()]} | {:error, term()}
  defp do_multi_vector_search(collection, query_vectors, opts) do
    limit = Keyword.get(opts, :limit, 10)
    metric = normalize_metric(Keyword.get(opts, :metric, collection.metric))

    with :ok <- validate_limit(limit),
         :ok <- validate_metric(metric),
         {:ok, query_vectors} <- prepare_query_vectors(collection, query_vectors),
         {:ok, embeddings} <- collection.store_mod.all(collection.store_state) do
      multi_vector_results(collection, query_vectors, embeddings, metric, limit)
    end
  end

  @doc false
  @spec hybrid_search(t(), [number()], keyword()) :: {:ok, [Result.t()]} | {:error, term()}
  def hybrid_search(collection, query, opts \\ [])

  def hybrid_search(%__MODULE__{} = collection, query, opts) when is_list(opts) do
    with :ok <- validate_options(opts, @hybrid_option_keys) do
      do_hybrid_search(collection, query, opts)
    end
  end

  def hybrid_search(%__MODULE__{}, _query, _opts), do: {:error, :invalid_options}

  @spec do_hybrid_search(t(), [number()], keyword()) :: {:ok, [Result.t()]} | {:error, term()}
  defp do_hybrid_search(collection, query, opts) do
    limit = Keyword.get(opts, :limit, 10)
    generators = Keyword.get(opts, :generators, default_hybrid_generators(collection))
    rerank = Keyword.get(opts, :rerank, :exact)

    with :ok <- validate_limit(limit),
         {:ok, query} <- prepare_query(collection, query),
         {:ok, candidates} <- hybrid_candidates(collection, query, generators, limit) do
      hybrid_rerank(collection, query, candidates, rerank, limit)
    end
  end

  @doc false
  @spec prepare_query(t(), [number()]) :: {:ok, [float()]} | {:error, term()}
  def prepare_query(%__MODULE__{store_mod: store_mod} = collection, query)
      when is_atom(store_mod),
      do: Index.prepare_query(collection, query)

  @doc false
  @spec close(t()) :: :ok | {:error, term()}
  def close(%__MODULE__{store_mod: ETS, store_state: store_state} = collection) do
    store_result = ETS.close(store_state)
    close_result(close_index(collection), store_result)
  end

  def close(%__MODULE__{} = collection) do
    index_result = close_index(collection)
    store_result = close_store(collection.store_mod, collection.store_state)

    close_result(index_result, store_result)
  end

  @doc false
  @spec ensure_open(t()) :: :ok | {:error, :closed}
  def ensure_open(%__MODULE__{store_mod: store_mod} = collection) when is_atom(store_mod),
    do: Index.ensure_open(collection)

  @spec close_result(:ok | {:error, term()}, :ok | {:error, term()}) ::
          :ok | {:error, term()}
  defp close_result(:ok, :ok), do: :ok
  defp close_result({:error, reason}, :ok), do: {:error, reason}
  defp close_result(:ok, {:error, reason}), do: {:error, reason}

  defp close_result({:error, index_reason}, {:error, store_reason}),
    do: {:error, {:close_failed, index_reason, store_reason}}

  @spec restore_collection(module(), term(), map(), keyword()) :: {:ok, t()} | {:error, term()}
  defp restore_collection(store_mod, store_state, config, opts) when is_map(config) do
    metric = config_option(config, opts, :metric, :cosine) |> normalize_metric()
    dimensions = config_option(config, opts, :dimensions, nil)
    normalize = config_option(config, opts, :normalize, default_normalize(metric))
    stored_index = Map.get(config, :index, :flat)
    index = Keyword.get(opts, :index, stored_index)

    inherited_options =
      if index == stored_index, do: Map.get(config, :index_options, []), else: []

    index_options = Keyword.get(opts, :index_options, inherited_options)
    score = config_option(config, opts, :score, :similarity)
    compressed = Map.get(config, :compressed, false)

    with :ok <- validate_snapshot_version(config),
         :ok <- validate_dimensions(dimensions),
         :ok <- validate_metric(metric),
         :ok <- validate_normalization(normalize),
         :ok <- validate_score_mode(score),
         :ok <- validate_boolean(compressed, :invalid_compressed),
         :ok <- validate_keyword(index_options, :invalid_index_options),
         {:ok, index_mod} <- index_module(index),
         {:ok, index_state} <- index_mod.new(metric, index_options) do
      {:ok,
       %__MODULE__{
         name: config_option(config, opts, :name, nil),
         dimensions: dimensions,
         metric: metric,
         normalize: normalize,
         score: score,
         store_mod: store_mod,
         store_state: store_state,
         index_mod: index_mod,
         index_state: index_state,
         index: index,
         index_options: index_options,
         compressed: compressed
       }}
    end
  end

  defp restore_collection(_store_mod, _store_state, _config, _opts),
    do: {:error, :invalid_snapshot}

  @spec restore_and_rebuild(module(), term(), map(), keyword()) ::
          {:ok, t()} | {:error, term()}
  defp restore_and_rebuild(store_mod, store_state, config, opts) do
    with {:ok, collection} <- restore_collection(store_mod, store_state, config, opts),
         {:ok, collection} <- rebuild_index(collection),
         :ok <- configure_store(collection),
         :ok <-
           register_cleanup(store_mod, store_state, collection.index_mod, collection.index_state) do
      {:ok, collection}
    end
  end

  # A handle retained by another process keeps a NIF resource alive. Keep
  # cleanup outside the snapshotted ETS table and only capture native state.
  @spec register_cleanup(module(), term(), module(), term()) :: :ok | {:error, :closed}
  defp register_cleanup(ETS, %{owner: owner}, mod, native)
       when mod in [Index.Flat, Index.HNSW] do
    Vettore.ETSOwner.on_creator_exit(owner, fn -> mod.close(%{index_state: native}) end)
  end

  defp register_cleanup(_store_mod, _store_state, _index_mod, _index_state), do: :ok

  @spec rebuild_index(t()) :: {:ok, t()} | {:error, term()}
  defp rebuild_index(%__MODULE__{} = collection) do
    with {:ok, embeddings} <- collection.store_mod.all(collection.store_state),
         :ok <- validate_snapshot_embeddings(collection, embeddings),
         {:ok, context} <- snapshot_index_context(collection),
         :ok <- collection.index_mod.put_many(context, Enum.sort_by(embeddings, & &1.id)) do
      {:ok, collection}
    end
  end

  defp snapshot_index_context(%__MODULE__{store_mod: ETS} = collection) do
    revision = ETS.revision()

    with :ok <- ETS.revise_snapshot(collection.store_state, revision),
         do: {:ok, versioned(collection, revision)}
  end

  defp snapshot_index_context(collection), do: {:ok, collection}

  defp versioned(%__MODULE__{} = collection, revision), do: %{collection | revision: revision}

  @spec configure_store(t()) :: :ok | {:error, term()}
  defp configure_store(%__MODULE__{} = collection) do
    if function_exported?(collection.store_mod, :configure, 2) do
      collection.store_mod.configure(collection.store_state, collection_config(collection))
    else
      :ok
    end
  end

  @spec collection_config(t()) :: map()
  defp collection_config(%__MODULE__{} = collection) do
    %{
      snapshot_version: @snapshot_version,
      name: collection.name,
      dimensions: collection.dimensions,
      metric: collection.metric,
      normalize: collection.normalize,
      score: collection.score,
      index: collection.index,
      index_options: collection.index_options,
      compressed: collection.compressed
    }
  end

  @spec rollback_insert(t(), [Embedding.t()]) :: :ok
  defp rollback_insert(%__MODULE__{} = collection, embeddings) do
    Enum.each(embeddings, fn embedding ->
      collection.index_mod.delete(collection, embedding.id)
      collection.store_mod.delete(collection.store_state, embedding.id)
    end)

    :ok
  end

  @spec put_prepared(t(), Embedding.t()) :: :ok | {:error, term()}
  defp put_prepared(%__MODULE__{store_mod: ETS} = collection, embedding) do
    revision = ETS.revision()

    ETS.put_indexed(
      collection.store_state,
      embedding,
      fn -> collection.index_mod.put(versioned(collection, revision), embedding) end,
      fn -> collection.index_mod.delete(collection, embedding.id) end,
      revision
    )
  end

  defp put_prepared(%__MODULE__{} = collection, embedding) do
    with :ok <- collection.store_mod.put(collection.store_state, embedding) do
      case collection.index_mod.put(collection, embedding) do
        :ok ->
          :ok

        {:error, reason} ->
          rollback_insert(collection, [embedding])
          {:error, reason}
      end
    end
  end

  @spec put_many_prepared(t(), [Embedding.t()]) :: :ok | {:error, term()}
  defp put_many_prepared(%__MODULE__{store_mod: ETS} = collection, embeddings) do
    revision = ETS.revision()

    ETS.put_many_indexed(
      collection.store_state,
      embeddings,
      fn -> collection.index_mod.put_many(versioned(collection, revision), embeddings) end,
      fn -> Enum.each(embeddings, &collection.index_mod.delete(collection, &1.id)) end,
      revision
    )
  end

  defp put_many_prepared(%__MODULE__{} = collection, embeddings) do
    with :ok <- collection.store_mod.put_many(collection.store_state, embeddings) do
      put_many_index(collection, embeddings)
    end
  end

  @spec delete_id(t(), String.t()) :: :ok | {:error, term()}
  defp delete_id(%__MODULE__{store_mod: ETS} = collection, id) do
    ETS.delete_indexed(collection.store_state, id, fn ->
      collection.index_mod.delete(collection, id)
    end)
  end

  defp delete_id(%__MODULE__{} = collection, id) do
    case collection.store_mod.get(collection.store_state, id) do
      {:ok, embedding} ->
        delete_existing(collection, id, embedding)

      {:error, :not_found} ->
        collection.index_mod.delete(collection, id)

      {:error, reason} ->
        {:error, reason}
    end
  end

  @spec put_many_index(t(), [Embedding.t()]) :: :ok | {:error, term()}
  defp put_many_index(%__MODULE__{} = collection, embeddings) do
    case collection.index_mod.put_many(collection, embeddings) do
      :ok ->
        :ok

      {:error, reason} ->
        rollback_insert(collection, embeddings)
        {:error, reason}
    end
  end

  @spec delete_existing(t(), String.t(), Embedding.t()) :: :ok | {:error, term()}
  defp delete_existing(%__MODULE__{} = collection, id, embedding) do
    with :ok <- collection.index_mod.delete(collection, id) do
      delete_stored_embedding(collection, id, embedding)
    end
  end

  @spec delete_stored_embedding(t(), String.t(), Embedding.t()) :: :ok | {:error, term()}
  defp delete_stored_embedding(%__MODULE__{} = collection, id, embedding) do
    case collection.store_mod.delete(collection.store_state, id) do
      :ok -> :ok
      {:error, reason} -> restore_deleted_index(collection, embedding, reason)
    end
  end

  @spec restore_deleted_index(t(), Embedding.t(), term()) :: {:error, term()}
  defp restore_deleted_index(%__MODULE__{} = collection, embedding, store_reason) do
    case collection.index_mod.put(collection, embedding) do
      :ok -> {:error, store_reason}
      {:error, index_reason} -> {:error, {:index_restore_failed, store_reason, index_reason}}
    end
  end

  @spec close_store(module(), term()) :: :ok | {:error, term()}
  defp close_store(store_mod, store_state) do
    if function_exported?(store_mod, :close, 1), do: store_mod.close(store_state), else: :ok
  end

  @spec close_index(t()) :: :ok | {:error, term()}
  defp close_index(%__MODULE__{} = collection) do
    if function_exported?(collection.index_mod, :close, 1),
      do: collection.index_mod.close(collection),
      else: :ok
  end

  @spec candidate_count(keyword(), pos_integer()) :: pos_integer()
  defp candidate_count(opts, limit),
    do: Keyword.get(opts, :candidates, default_candidate_count(limit))

  @spec default_candidate_count(pos_integer()) :: pos_integer()
  defp default_candidate_count(limit),
    do: min(max(limit * 10, limit), @max_candidate_count)

  @spec default_hybrid_generators(t()) :: [hybrid_generator()]
  defp default_hybrid_generators(%__MODULE__{index: :hnsw}), do: [:hnsw, :quantized]
  defp default_hybrid_generators(%__MODULE__{}), do: [:funnel, :quantized]

  @spec hybrid_candidates(t(), [float()], [hybrid_generator()], pos_integer()) ::
          {:ok, [Embedding.t()]} | {:error, term()}
  defp hybrid_candidates(%__MODULE__{} = collection, query, generators, limit)
       when is_list(generators) and generators != [] do
    with {:ok, {cached_embeddings, revisions}} <- hybrid_store_snapshot(collection, generators),
         {:ok, groups} <-
           collect_hybrid_groups(collection, query, generators, limit, cached_embeddings) do
      embeddings = groups |> Enum.reverse() |> List.flatten()
      Candidates.materialize(collection, unique_embeddings(embeddings), revisions)
    end
  end

  defp hybrid_candidates(_collection, _query, _generators, _limit),
    do: {:error, :invalid_generators}

  @spec collect_hybrid_groups(
          t(),
          [float()],
          [hybrid_generator()],
          pos_integer(),
          [Embedding.t()] | nil
        ) :: {:ok, [[Embedding.t()]]} | {:error, term()}
  defp collect_hybrid_groups(collection, query, generators, limit, cached_embeddings) do
    Enum.reduce_while(generators, {:ok, []}, fn generator, {:ok, acc} ->
      case run_hybrid_generator(collection, query, generator, limit, cached_embeddings) do
        {:ok, embeddings} -> {:cont, {:ok, [embeddings | acc]}}
        {:error, reason} -> {:halt, {:error, reason}}
      end
    end)
  end

  @spec hybrid_store_snapshot(t(), [hybrid_generator()]) ::
          {:ok, {[Embedding.t()] | nil, Index.revisions()}} | {:error, term()}
  defp hybrid_store_snapshot(collection, generators) do
    snapshot_generators =
      if projected_quantized?(collection), do: [:funnel], else: [:funnel, :quantized]

    needs_snapshot? =
      Enum.any?(generators, fn
        {name, _opts} -> name in snapshot_generators
        name -> name in snapshot_generators
      end)

    if needs_snapshot?, do: Candidates.load(collection), else: {:ok, {nil, nil}}
  end

  @spec run_hybrid_generator(
          t(),
          [float()],
          hybrid_generator(),
          pos_integer(),
          [Embedding.t()] | nil
        ) ::
          {:ok, [Embedding.t()]} | {:error, term()}
  defp run_hybrid_generator(collection, query, generator, limit, embeddings)
       when is_atom(generator) do
    run_hybrid_generator(collection, query, {generator, []}, limit, embeddings)
  end

  defp run_hybrid_generator(collection, query, {name, opts}, limit, embeddings)
       when is_atom(name) and is_list(opts) do
    with :ok <- validate_generator_options(name, opts) do
      opts = Keyword.put_new(opts, :candidates, default_candidate_count(limit))

      case name do
        :funnel -> funnel_candidates(collection, query, opts, limit, embeddings)
        :quantized -> quantized_candidates(collection, query, opts, limit, embeddings)
        :search -> index_candidates(collection, query, opts, limit)
        :hnsw -> hnsw_candidates(collection, query, opts, limit)
      end
    end
  end

  defp run_hybrid_generator(_collection, _query, generator, _limit, _embeddings),
    do: {:error, {:invalid_generator, generator}}

  @spec funnel_candidates(t(), [float()], keyword(), pos_integer(), [Embedding.t()]) ::
          {:ok, [Embedding.t()]} | {:error, term()}
  defp funnel_candidates(collection, query, opts, limit, embeddings) do
    candidates = candidate_count(opts, limit)
    stages = funnel_stages(collection, opts)

    with :ok <- validate_generator_candidates(candidates),
         :ok <- validate_funnel_stages(stages, collection.dimensions) do
      funnel_stage_embeddings(collection, embeddings, query, stages, candidates)
    end
  end

  @spec quantized_candidates(t(), [float()], keyword(), pos_integer(), [Embedding.t()] | nil) ::
          {:ok, [Embedding.t()]} | {:error, term()}
  defp quantized_candidates(collection, query, opts, limit, embeddings) do
    candidates = candidate_count(opts, limit)

    with :ok <- validate_generator_candidates(candidates) do
      if embeddings == nil,
        do: quantized_stage_embeddings(collection, query, candidates),
        else: quantized_stage_embeddings(collection, embeddings, query, candidates)
    end
  end

  @spec index_candidates(t(), [float()], keyword(), pos_integer()) ::
          {:ok, [Embedding.t()]} | {:error, term()}
  defp index_candidates(collection, query, opts, limit) do
    candidate_limit = candidate_count(opts, limit)

    with :ok <- validate_generator_candidates(candidate_limit),
         {:ok, results} <- search(collection, query, limit: candidate_limit) do
      fetch_result_embeddings(collection, results)
    end
  end

  @spec hnsw_candidates(t(), [float()], keyword(), pos_integer()) ::
          {:ok, [Embedding.t()]} | {:error, term()}
  defp hnsw_candidates(%__MODULE__{index: :hnsw} = collection, query, opts, limit) do
    index_candidates(collection, query, opts, limit)
  end

  defp hnsw_candidates(_collection, _query, _opts, _limit), do: {:error, :hnsw_index_required}

  @spec fetch_result_embeddings(t(), [Result.t()]) :: {:ok, [Embedding.t()]} | {:error, term()}
  defp fetch_result_embeddings(collection, results) do
    Enum.reduce_while(results, {:ok, []}, fn %Result{id: id}, {:ok, acc} ->
      case get(collection, id) do
        {:ok, embedding} -> {:cont, {:ok, [embedding | acc]}}
        {:error, :not_found} -> {:cont, {:ok, acc}}
        {:error, reason} -> {:halt, {:error, reason}}
      end
    end)
    |> case do
      {:ok, embeddings} -> {:ok, Enum.reverse(embeddings)}
      {:error, reason} -> {:error, reason}
    end
  end

  @spec unique_embeddings([Embedding.t()]) :: [Embedding.t()]
  defp unique_embeddings(embeddings) do
    embeddings
    |> Enum.reduce({[], MapSet.new()}, fn %Embedding{id: id} = embedding, {acc, seen} ->
      if MapSet.member?(seen, id) do
        {acc, seen}
      else
        {[embedding | acc], MapSet.put(seen, id)}
      end
    end)
    |> elem(0)
    |> Enum.reverse()
  end

  @spec hybrid_rerank(t(), [float()], [Embedding.t()], hybrid_rerank(), pos_integer()) ::
          {:ok, [Result.t()]} | {:error, term()}
  defp hybrid_rerank(collection, query, candidates, :exact, limit) do
    exact_rerank(collection, query, candidates, limit)
  end

  defp hybrid_rerank(collection, _query, candidates, {:multi_vector, query_vectors}, limit) do
    multi_vector_hybrid_rerank(collection, candidates, query_vectors, [], limit)
  end

  defp hybrid_rerank(collection, _query, candidates, {:multi_vector, query_vectors, opts}, limit)
       when is_list(opts) do
    multi_vector_hybrid_rerank(collection, candidates, query_vectors, opts, limit)
  end

  defp hybrid_rerank(_collection, _query, _candidates, rerank, _limit),
    do: {:error, {:invalid_rerank, rerank}}

  @spec multi_vector_hybrid_rerank(t(), [Embedding.t()], [[number()]], keyword(), pos_integer()) ::
          {:ok, [Result.t()]} | {:error, term()}
  defp multi_vector_hybrid_rerank(collection, candidates, query_vectors, opts, limit) do
    with :ok <- validate_options(opts, [:metric]),
         metric = normalize_metric(Keyword.get(opts, :metric, collection.metric)),
         :ok <- validate_metric(metric),
         {:ok, query_vectors} <- prepare_query_vectors(collection, query_vectors) do
      multi_vector_results(collection, query_vectors, candidates, metric, limit)
    end
  end

  @spec funnel_stages(t(), keyword()) :: [pos_integer()]
  defp funnel_stages(%__MODULE__{} = collection, opts) do
    cond do
      Keyword.has_key?(opts, :stages) ->
        Keyword.fetch!(opts, :stages)

      Keyword.has_key?(opts, :dimensions) ->
        [Keyword.fetch!(opts, :dimensions)]

      true ->
        [min(collection.dimensions, 128)]
    end
  end

  @spec funnel_stage_embeddings(t(), [Embedding.t()], [float()], [pos_integer()], pos_integer()) ::
          {:ok, [Embedding.t()]} | {:error, term()}
  defp funnel_stage_embeddings(collection, embeddings, query, stages, candidates) do
    stage_count = length(stages)

    stages
    |> Enum.with_index()
    |> Enum.reduce_while({:ok, embeddings}, fn {dimensions, index}, {:ok, acc} ->
      stage_candidates = min(candidates * (stage_count - index), @max_nif_usize)

      case funnel_stage(collection, acc, query, dimensions, stage_candidates) do
        {:ok, next} -> {:cont, {:ok, next}}
        {:error, reason} -> {:halt, {:error, reason}}
      end
    end)
  end

  @spec funnel_stage(t(), [Embedding.t()], [float()], pos_integer(), pos_integer()) ::
          {:ok, [Embedding.t()]} | {:error, term()}
  defp funnel_stage(collection, embeddings, query, dimensions, candidates) do
    with {:ok, scored} <- score_embeddings(collection, embeddings, query, candidates, dimensions) do
      {:ok, Enum.map(scored, fn {_result, embedding} -> embedding end)}
    end
  end

  @spec projected_quantized?(t()) :: boolean()
  defp projected_quantized?(collection),
    do: collection.store_mod == ETS and collection.metric not in [:hamming, :jaccard]

  @spec quantized_stage_embeddings(t(), [float()], pos_integer()) ::
          {:ok, [Embedding.t()]} | {:error, term()}
  defp quantized_stage_embeddings(collection, query, candidates) do
    if projected_quantized?(collection) do
      projected_quantized_candidates(collection, query, candidates)
    else
      with {:ok, {rows, revisions}} <- Candidates.load(collection),
           {:ok, selected} <- quantized_stage_embeddings(collection, rows, query, candidates) do
        Candidates.materialize(collection, selected, revisions)
      end
    end
  end

  @spec quantized_stage_embeddings(t(), [Embedding.t()], [float()], pos_integer()) ::
          {:ok, [Embedding.t()]} | {:error, term()}
  defp quantized_stage_embeddings(
         %__MODULE__{metric: metric} = collection,
         embeddings,
         query,
         candidates
       )
       when metric in [:hamming, :jaccard] do
    # Sign compression encodes negative/positive values, whereas these metrics
    # treat every non-zero coordinate as true. Use their exact native top-k so
    # candidate pruning cannot discard the real nearest record.
    funnel_stage(collection, embeddings, query, collection.dimensions, candidates)
  end

  defp quantized_stage_embeddings(collection, embeddings, query, candidates) do
    with {:ok, query_bits} <- compress_vector(query) do
      binary_candidate_embeddings(embeddings, query_bits, collection.dimensions, candidates)
    end
  end

  defp projected_quantized_candidates(collection, query, candidates) do
    %{store_state: state, dimensions: dimensions} = collection

    with {:ok, query_bits} <- compress_vector(query),
         {:ok, rows} <- ETS.binary_rows(state),
         {:ok, vectors} <- projected_binary_vectors(rows, state, dimensions),
         {:ok, hits} <- Nifs.binary_top_k(vectors, query_bits, dimensions, candidates) do
      revisions = Map.new(rows, fn {id, revision, _words} -> {id, revision} end)

      collect_projected(hits, fn {id, _distance} ->
        ETS.fetch_revision(state, id, Map.fetch!(revisions, id))
      end)
    end
  end

  defp projected_binary_vectors(rows, state, dimensions) do
    collect_projected(rows, fn {id, revision, words} ->
      with {:ok, words} <- projected_binary_vector(state, id, revision, words, dimensions) do
        {:ok, {id, words}}
      end
    end)
  end

  defp projected_binary_vector(_state, _id, _revision, words, dimensions) when is_list(words) do
    with :ok <- validate_binary_words(words, dimensions), do: {:ok, words}
  end

  defp projected_binary_vector(state, id, revision, _words, dimensions) do
    with {:ok, embedding} <- ETS.fetch_revision(state, id, revision) do
      binary_vector(embedding, dimensions)
    end
  end

  defp collect_projected(entries, fun) do
    Enum.reduce_while(entries, {:ok, []}, fn entry, {:ok, acc} ->
      case fun.(entry) do
        {:ok, item} -> {:cont, {:ok, [item | acc]}}
        {:error, :not_found} -> {:cont, {:ok, acc}}
        {:error, _reason} = error -> {:halt, error}
      end
    end)
  end

  @spec binary_candidate_embeddings(
          [Embedding.t()],
          [non_neg_integer()],
          pos_integer(),
          pos_integer()
        ) :: {:ok, [Embedding.t()]} | {:error, term()}
  defp binary_candidate_embeddings(embeddings, query_bits, dimensions, candidates) do
    with :ok <- validate_runtime_embeddings(embeddings),
         {:ok, vectors} <- binary_vectors(embeddings, dimensions),
         {:ok, hits} <- Nifs.binary_top_k(vectors, query_bits, dimensions, candidates) do
      by_id = Map.new(embeddings, &{&1.id, &1})

      {:ok,
       Enum.flat_map(hits, fn {id, _distance} ->
         case Map.fetch(by_id, id) do
           {:ok, embedding} -> [embedding]
           :error -> []
         end
       end)}
    end
  end

  @spec binary_vectors([Embedding.t()], pos_integer()) ::
          {:ok, [{String.t(), [non_neg_integer()]}]} | {:error, term()}
  defp binary_vectors(embeddings, dimensions) do
    Enum.reduce_while(embeddings, {:ok, []}, fn embedding, {:ok, acc} ->
      case binary_vector(embedding, dimensions) do
        {:ok, words} -> {:cont, {:ok, [{embedding.id, words} | acc]}}
        {:error, reason} -> {:halt, {:error, reason}}
      end
    end)
    |> case do
      {:ok, vectors} -> {:ok, Enum.reverse(vectors)}
      {:error, reason} -> {:error, reason}
    end
  end

  @spec binary_vector(Embedding.t(), pos_integer()) ::
          {:ok, [non_neg_integer()]}
          | {:error, :dimension_mismatch | :invalid_binary_vector | :invalid_vector}
  defp binary_vector(%Embedding{binary_vector: binary_vector}, dimensions)
       when is_list(binary_vector) do
    with :ok <- validate_binary_words(binary_vector, dimensions), do: {:ok, binary_vector}
  end

  defp binary_vector(%Embedding{vector: vector}, dimensions) do
    with :ok <- validate_vector(vector, dimensions), do: compress_vector(vector)
  end

  @spec multi_vector_results(t(), [[float()]], [Embedding.t()], atom(), pos_integer()) ::
          {:ok, [Result.t()]} | {:error, term()}
  defp multi_vector_results(collection, query_vectors, embeddings, metric, limit) do
    with :ok <- validate_runtime_embeddings(embeddings),
         {:ok, documents} <- multi_vector_documents(embeddings, collection.dimensions),
         {:ok, hits} <-
           Nifs.multi_vector_top_k(documents, query_vectors, metric_code(metric), limit)
           |> normalize_multi_vector_error() do
      by_id = Map.new(embeddings, &{&1.id, &1})

      {:ok,
       Enum.flat_map(hits, fn {id, score} ->
         case Map.fetch(by_id, id) do
           {:ok, embedding} -> [to_multi_vector_result(collection, embedding, score, metric)]
           :error -> []
         end
       end)}
    end
  end

  @spec normalize_multi_vector_error(term()) :: term()
  defp normalize_multi_vector_error({:error, reason}) when is_binary(reason),
    do: {:error, Map.get(@multi_vector_error_reasons, reason, reason)}

  defp normalize_multi_vector_error(other), do: other

  @spec document_vectors(Embedding.t()) :: [[float()]]
  defp document_vectors(%Embedding{vectors: vectors}) when is_list(vectors) and vectors != [],
    do: vectors

  defp document_vectors(%Embedding{vector: vector}), do: [vector]

  @spec multi_vector_documents([Embedding.t()], pos_integer()) ::
          {:ok, [{String.t(), [[float()]]}]} | {:error, term()}
  defp multi_vector_documents(embeddings, dimensions) do
    Enum.reduce_while(embeddings, {:ok, []}, fn embedding, {:ok, acc} ->
      vectors = document_vectors(embedding)

      case validate_document_vectors(vectors, dimensions) do
        :ok -> {:cont, {:ok, [{embedding.id, vectors} | acc]}}
        {:error, reason} -> {:halt, {:error, reason}}
      end
    end)
    |> case do
      {:ok, documents} -> {:ok, Enum.reverse(documents)}
      {:error, reason} -> {:error, reason}
    end
  end

  @spec validate_document_vectors([[term()]], pos_integer()) :: :ok | {:error, term()}
  defp validate_document_vectors(vectors, dimensions) do
    Enum.reduce_while(vectors, :ok, fn vector, :ok ->
      case validate_vector(vector, dimensions) do
        :ok -> {:cont, :ok}
        {:error, :invalid_vector} -> {:halt, {:error, :invalid_multi_vector}}
        {:error, reason} -> {:halt, {:error, reason}}
      end
    end)
  end

  @spec to_multi_vector_result(t(), Embedding.t(), number(), atom()) :: Result.t()
  defp to_multi_vector_result(%__MODULE__{}, %Embedding{} = embedding, score, metric) do
    %Result{
      id: embedding.id,
      value: embedding.value,
      score: score / 1,
      distance: nil,
      metric: metric,
      metadata: embedding.metadata
    }
  end

  @spec exact_rerank(t(), [float()], [Embedding.t()], pos_integer()) ::
          {:ok, [Result.t()]} | {:error, term()}
  defp exact_rerank(%__MODULE__{} = collection, query, embeddings, limit) do
    with {:ok, scored} <-
           score_embeddings(collection, embeddings, query, limit, collection.dimensions) do
      {:ok, Enum.map(scored, fn {result, _embedding} -> result end)}
    end
  end

  @spec score_embeddings(t(), [Embedding.t()], [float()], pos_integer(), pos_integer()) ::
          {:ok, [{Result.t(), Embedding.t()}]} | {:error, term()}
  defp score_embeddings(%__MODULE__{} = collection, embeddings, query, limit, dimensions) do
    with :ok <- validate_runtime_embeddings(embeddings),
         {:ok, vectors} <- scoring_vectors(embeddings, collection.dimensions),
         workload = length(vectors) * dimensions,
         compute_options =
           Keyword.take(collection.index_options, [:gpu, :gpu_fallback, :gpu_min_size]),
         {:ok, hits} <-
           run_vector_top_k(
             compute_options,
             workload,
             vectors,
             query,
             collection.metric,
             dimensions,
             limit
           ) do
      by_id = Map.new(embeddings, &{&1.id, &1})

      {:ok,
       Enum.flat_map(hits, fn {id, raw} ->
         case Map.fetch(by_id, id) do
           {:ok, embedding} -> [{to_result(collection, embedding, raw), embedding}]
           :error -> []
         end
       end)}
    end
  end

  @spec run_vector_top_k(
          keyword(),
          non_neg_integer(),
          [{String.t(), [float()]}],
          [float()],
          Distance.metric(),
          pos_integer(),
          non_neg_integer()
        ) :: {:ok, [{String.t(), float()}]} | {:error, term()}
  defp run_vector_top_k(options, workload, vectors, query, metric, dimensions, limit) do
    metric = metric_code(metric)

    Compute.run(
      options,
      workload,
      fn -> Nifs.vector_top_k(vectors, query, metric, dimensions, limit) end,
      fn -> Nifs.gpu_vector_top_k(vectors, query, metric, dimensions, limit) end
    )
    |> Compute.normalize_search_result()
  end

  @spec scoring_vectors([Embedding.t()], pos_integer()) ::
          {:ok, [{String.t(), [float()]}]} | {:error, term()}
  defp scoring_vectors(embeddings, dimensions) do
    Enum.reduce_while(embeddings, {:ok, []}, fn embedding, {:ok, acc} ->
      case validate_vector(embedding.vector, dimensions) do
        :ok -> {:cont, {:ok, [{embedding.id, embedding.vector} | acc]}}
        {:error, reason} -> {:halt, {:error, reason}}
      end
    end)
    |> case do
      {:ok, vectors} -> {:ok, Enum.reverse(vectors)}
      {:error, reason} -> {:error, reason}
    end
  end

  @spec to_result(t(), Embedding.t(), number()) :: Result.t()
  defp to_result(%__MODULE__{} = collection, %Embedding{} = embedding, raw) do
    {score, distance} = Distance.result_values(collection.metric, raw, collection.score)

    %Result{
      id: embedding.id,
      value: embedding.value,
      score: score,
      distance: distance,
      metric: collection.metric,
      metadata: embedding.metadata
    }
  end

  @spec validate_limit(term()) :: :ok | {:error, :invalid_limit}
  defp validate_limit(limit)
       when is_integer(limit) and limit > 0 and limit <= @max_nif_usize,
       do: :ok

  defp validate_limit(_limit), do: {:error, :invalid_limit}

  @spec validate_candidates(term(), pos_integer()) :: :ok | {:error, :invalid_candidates}
  defp validate_candidates(candidates, limit)
       when is_integer(candidates) and candidates >= limit and candidates > 0 and
              candidates <= @max_candidate_count,
       do: :ok

  defp validate_candidates(_candidates, _limit), do: {:error, :invalid_candidates}

  @spec validate_generator_candidates(term()) :: :ok | {:error, :invalid_candidates}
  defp validate_generator_candidates(candidates)
       when is_integer(candidates) and candidates > 0 and candidates <= @max_candidate_count,
       do: :ok

  defp validate_generator_candidates(_candidates), do: {:error, :invalid_candidates}

  @spec validate_funnel_stages(term(), pos_integer()) :: :ok | {:error, :invalid_stages}
  defp validate_funnel_stages(stages, dimensions) when is_list(stages) and stages != [] do
    if Enum.all?(stages, &(is_integer(&1) and &1 > 0 and &1 <= dimensions)) do
      :ok
    else
      {:error, :invalid_stages}
    end
  end

  defp validate_funnel_stages(_stages, _dimensions), do: {:error, :invalid_stages}

  @spec config_option(map(), keyword(), atom(), term()) :: term()
  defp config_option(config, opts, key, default) do
    Keyword.get(opts, key, Map.get(config, key, default))
  end

  @spec prepare_embedding(t(), embedding_input()) :: {:ok, Embedding.t()} | {:error, term()}
  defp prepare_embedding(%__MODULE__{} = collection, embedding) do
    with {:ok, %Embedding{} = embedding} <- to_embedding(embedding),
         {:ok, id} <- embedding_id(embedding),
         {:ok, vectors} <- prepare_embedding_vectors(collection, embedding.vectors),
         {:ok, vector} <- prepare_primary_vector(collection, embedding.vector, vectors),
         {:ok, binary_vector} <- compress_vector(vector) do
      {:ok,
       %Embedding{
         embedding
         | id: id,
           value: embedding.value || id,
           vector: vector,
           vectors: vectors,
           binary_vector: binary_vector
       }}
    end
  end

  @spec compress_vector([number()]) ::
          {:ok, [non_neg_integer()]} | {:error, :invalid_vector}
  defp compress_vector(vector) do
    case Distance.compress_f32_vector(vector) do
      words when is_list(words) -> {:ok, words}
      {:error, :invalid_vector} = error -> error
    end
  end

  @spec prepare_embeddings(t(), [embedding_input()]) ::
          {:ok, [Embedding.t()]} | {:error, term()}
  defp prepare_embeddings(%__MODULE__{} = collection, embeddings) do
    Enum.reduce_while(embeddings, {:ok, []}, fn embedding, {:ok, acc} ->
      case prepare_embedding(collection, embedding) do
        {:ok, embedding} -> {:cont, {:ok, [embedding | acc]}}
        {:error, reason} -> {:halt, {:error, reason}}
      end
    end)
    |> case do
      {:ok, prepared} -> {:ok, Enum.reverse(prepared)}
      {:error, reason} -> {:error, reason}
    end
  end

  @spec prepare_query_vectors(t(), term()) :: {:ok, [[float()]]} | {:error, term()}
  defp prepare_query_vectors(%__MODULE__{} = collection, vectors) do
    prepare_vectors(collection, vectors, :invalid_multi_vector)
  end

  @spec prepare_embedding_vectors(t(), term()) :: {:ok, [[float()]] | nil} | {:error, term()}
  defp prepare_embedding_vectors(_collection, nil), do: {:ok, nil}

  defp prepare_embedding_vectors(%__MODULE__{} = collection, vectors) do
    prepare_vectors(collection, vectors, :invalid_multi_vector)
  end

  @spec prepare_vectors(t(), term(), term()) :: {:ok, [[float()]]} | {:error, term()}
  defp prepare_vectors(%__MODULE__{} = collection, vectors, _invalid_reason)
       when is_list(vectors) and vectors != [] do
    Enum.reduce_while(vectors, {:ok, []}, fn vector, {:ok, acc} ->
      with :ok <- validate_vector(vector, collection.dimensions),
           {:ok, vector} <- Distance.normalize(vector, collection.normalize) do
        {:cont, {:ok, [vector | acc]}}
      else
        {:error, reason} -> {:halt, {:error, reason}}
      end
    end)
    |> case do
      {:ok, vectors} -> {:ok, Enum.reverse(vectors)}
      {:error, reason} -> {:error, reason}
    end
  end

  defp prepare_vectors(_collection, _vectors, invalid_reason), do: {:error, invalid_reason}

  @spec prepare_primary_vector(t(), term(), [[float()]] | nil) ::
          {:ok, [float()]} | {:error, term()}
  defp prepare_primary_vector(%__MODULE__{} = collection, nil, vectors) when is_list(vectors) do
    vectors
    |> mean_vector(collection.dimensions)
    |> Distance.normalize(collection.normalize)
  end

  defp prepare_primary_vector(%__MODULE__{} = collection, vector, _vectors) do
    with :ok <- validate_vector(vector, collection.dimensions) do
      Distance.normalize(vector, collection.normalize)
    end
  end

  @spec mean_vector([[float()]], pos_integer()) :: [float()]
  defp mean_vector(vectors, dimensions) do
    count = length(vectors)

    vectors
    |> Enum.reduce(List.duplicate(0.0, dimensions), fn vector, acc ->
      Enum.zip_with(acc, vector, &(&1 + &2))
    end)
    |> Enum.map(&(&1 / count))
  end

  @spec to_embedding(embedding_input() | term()) ::
          {:ok, Embedding.t()} | {:error, :invalid_embedding}
  defp to_embedding(%Embedding{} = embedding), do: {:ok, embedding}

  defp to_embedding(%{id: id, vector: vector} = map) do
    {:ok,
     %Embedding{
       id: id,
       value: Map.get(map, :value, id),
       vector: vector,
       vectors: Map.get(map, :vectors),
       metadata: Map.get(map, :metadata)
     }}
  end

  defp to_embedding(%{id: id, vectors: vectors} = map) do
    {:ok,
     %Embedding{
       id: id,
       value: Map.get(map, :value, id),
       vector: nil,
       vectors: vectors,
       metadata: Map.get(map, :metadata)
     }}
  end

  defp to_embedding(%{value: value, vector: vector} = map) do
    {:ok,
     %Embedding{
       id: nil,
       value: value,
       vector: vector,
       vectors: Map.get(map, :vectors),
       metadata: Map.get(map, :metadata)
     }}
  end

  defp to_embedding(%{value: value, vectors: vectors} = map) do
    {:ok,
     %Embedding{
       id: nil,
       value: value,
       vector: nil,
       vectors: vectors,
       metadata: Map.get(map, :metadata)
     }}
  end

  defp to_embedding(_embedding), do: {:error, :invalid_embedding}

  @spec embedding_id(Embedding.t()) ::
          {:ok, String.t()} | {:error, :missing_id | :invalid_id}
  defp embedding_id(%Embedding{} = embedding), do: Identifier.embedding_id(embedding)

  @spec validate_dimensions(term()) :: :ok | {:error, :invalid_dimensions}
  defp validate_dimensions(dimensions) when is_integer(dimensions) and dimensions > 0, do: :ok
  defp validate_dimensions(_dimensions), do: {:error, :invalid_dimensions}

  @spec validate_metric(atom()) :: :ok | {:error, :invalid_metric}
  defp validate_metric(metric) when metric in @metrics, do: :ok
  defp validate_metric(_metric), do: {:error, :invalid_metric}

  @spec validate_vector(term(), pos_integer()) ::
          :ok | {:error, :dimension_mismatch | :invalid_vector}
  defp validate_vector(vector, dimensions) when is_list(vector) do
    cond do
      length(vector) != dimensions -> {:error, :dimension_mismatch}
      Enum.all?(vector, &finite_f32?/1) -> :ok
      true -> {:error, :invalid_vector}
    end
  end

  defp validate_vector(_vector, _dimensions), do: {:error, :invalid_vector}

  @spec validate_normalization(term()) :: :ok | {:error, :invalid_normalization}
  defp validate_normalization(normalization) when normalization in @normalizations, do: :ok
  defp validate_normalization(_normalization), do: {:error, :invalid_normalization}

  @spec validate_score_mode(term()) :: :ok | {:error, :invalid_score_mode}
  defp validate_score_mode(score_mode) when score_mode in @score_modes, do: :ok
  defp validate_score_mode(_score_mode), do: {:error, :invalid_score_mode}

  @spec validate_boolean(term(), atom()) :: :ok | {:error, atom()}
  defp validate_boolean(value, _reason) when is_boolean(value), do: :ok
  defp validate_boolean(_value, reason), do: {:error, reason}

  @spec validate_keyword(term(), atom()) :: :ok | {:error, atom()}
  defp validate_keyword(value, reason) when is_list(value) do
    if Keyword.keyword?(value), do: :ok, else: {:error, reason}
  end

  defp validate_keyword(_value, reason), do: {:error, reason}

  @spec validate_options(keyword(), [atom()]) :: :ok | {:error, term()}
  defp validate_options(opts, allowed_keys) when is_list(opts) do
    cond do
      not Keyword.keyword?(opts) ->
        {:error, :invalid_options}

      duplicate = duplicate_key(opts) ->
        {:error, {:duplicate_option, duplicate}}

      unsupported = Enum.find(Keyword.keys(opts), &(&1 not in allowed_keys)) ->
        {:error, {:unsupported_option, unsupported}}

      true ->
        :ok
    end
  end

  @spec validate_generator_options(atom(), term()) :: :ok | {:error, term()}
  defp validate_generator_options(:funnel, opts),
    do: validate_options(opts, [:candidates, :stages, :dimensions])

  defp validate_generator_options(name, opts) when name in [:quantized, :search, :hnsw],
    do: validate_options(opts, [:candidates])

  defp validate_generator_options(name, _opts), do: {:error, {:unknown_generator, name}}

  @spec duplicate_key(keyword()) :: atom() | nil
  defp duplicate_key(opts) do
    opts
    |> Keyword.keys()
    |> Enum.reduce_while(MapSet.new(), fn key, seen ->
      if MapSet.member?(seen, key),
        do: {:halt, key},
        else: {:cont, MapSet.put(seen, key)}
    end)
    |> case do
      %MapSet{} -> nil
      key -> key
    end
  end

  @spec validate_snapshot_options(term()) :: :ok | {:error, term()}
  defp validate_snapshot_options(opts) when is_list(opts) do
    cond do
      not Keyword.keyword?(opts) ->
        {:error, :invalid_snapshot_options}

      duplicate = duplicate_key(opts) ->
        {:error, {:duplicate_snapshot_override, duplicate}}

      unsupported = Enum.find(Keyword.keys(opts), &(&1 not in @snapshot_override_keys)) ->
        {:error, {:unsupported_snapshot_override, unsupported}}

      true ->
        :ok
    end
  end

  @spec validate_snapshot_version(map()) :: :ok | {:error, :unsupported_snapshot_version}
  defp validate_snapshot_version(config) do
    case Map.get(config, :snapshot_version, 0) do
      version when version in [0, 1, @snapshot_version] -> :ok
      _version -> {:error, :unsupported_snapshot_version}
    end
  end

  @spec validate_snapshot_embeddings(t(), term()) :: :ok | {:error, term()}
  defp validate_snapshot_embeddings(%__MODULE__{} = collection, embeddings)
       when is_list(embeddings) do
    Enum.reduce_while(embeddings, :ok, fn
      %Embedding{} = embedding, :ok ->
        with {:ok, _id} <- embedding_id(embedding),
             :ok <- validate_vector(embedding.vector, collection.dimensions),
             :ok <- validate_optional_vectors(embedding.vectors, collection.dimensions),
             :ok <- validate_binary_vector(embedding.binary_vector, collection.dimensions) do
          {:cont, :ok}
        else
          {:error, reason} -> {:halt, {:error, {:invalid_snapshot_record, reason}}}
        end

      _embedding, :ok ->
        {:halt, {:error, {:invalid_snapshot_record, :invalid_embedding}}}
    end)
  end

  defp validate_snapshot_embeddings(_collection, _embeddings), do: {:error, :invalid_snapshot}

  @spec validate_runtime_embeddings(term()) ::
          :ok | {:error, :duplicate_id | :invalid_embedding | :invalid_id}
  defp validate_runtime_embeddings(embeddings) when is_list(embeddings) do
    Enum.reduce_while(embeddings, {:ok, MapSet.new()}, fn
      %Embedding{id: id}, {:ok, seen} when is_binary(id) and id != "" ->
        cond do
          String.valid?(id) == false -> {:halt, {:error, :invalid_id}}
          MapSet.member?(seen, id) -> {:halt, {:error, :duplicate_id}}
          true -> {:cont, {:ok, MapSet.put(seen, id)}}
        end

      _embedding, _acc ->
        {:halt, {:error, :invalid_embedding}}
    end)
    |> case do
      {:ok, _seen} -> :ok
      {:error, reason} -> {:error, reason}
    end
  end

  defp validate_runtime_embeddings(_embeddings), do: {:error, :invalid_embedding}

  @spec validate_optional_vectors(term(), pos_integer()) :: :ok | {:error, term()}
  defp validate_optional_vectors(nil, _dimensions), do: :ok

  defp validate_optional_vectors(vectors, dimensions) when is_list(vectors) and vectors != [] do
    if Enum.all?(vectors, &(validate_vector(&1, dimensions) == :ok)),
      do: :ok,
      else: {:error, :invalid_multi_vector}
  end

  defp validate_optional_vectors(_vectors, _dimensions), do: {:error, :invalid_multi_vector}

  @spec validate_binary_vector(term(), pos_integer()) :: :ok | {:error, :invalid_binary_vector}
  defp validate_binary_vector(words, dimensions) do
    cond do
      is_nil(words) ->
        :ok

      is_list(words) ->
        validate_binary_words(words, dimensions)

      true ->
        {:error, :invalid_binary_vector}
    end
  end

  @spec validate_binary_words([term()], pos_integer()) :: :ok | {:error, :invalid_binary_vector}
  defp validate_binary_words(words, dimensions) do
    expected_words = div(dimensions + 63, 64)

    if length(words) == expected_words and
         Enum.all?(words, &(is_integer(&1) and &1 >= 0 and &1 <= 18_446_744_073_709_551_615)) do
      :ok
    else
      {:error, :invalid_binary_vector}
    end
  end

  @spec finite_f32?(term()) :: boolean()
  defp finite_f32?(value) when is_integer(value), do: value >= -@f32_max and value <= @f32_max

  defp finite_f32?(value) when is_float(value),
    do: value >= -@f32_max and value <= @f32_max

  defp finite_f32?(_value), do: false

  @spec store_module(:ets | module() | term()) :: {:ok, module()} | {:error, :invalid_store}
  defp store_module(:ets), do: {:ok, Vettore.Store.ETS}

  defp store_module(module) when is_atom(module) do
    if valid_module?(module, @store_callbacks), do: {:ok, module}, else: {:error, :invalid_store}
  end

  defp store_module(_store), do: {:error, :invalid_store}

  @spec index_module(:flat | :hnsw | module() | term()) ::
          {:ok, module()} | {:error, :invalid_index}
  defp index_module(:flat), do: {:ok, Vettore.Index.Flat}
  defp index_module(:hnsw), do: {:ok, Vettore.Index.HNSW}

  defp index_module(module) when is_atom(module) do
    if valid_module?(module, @index_callbacks), do: {:ok, module}, else: {:error, :invalid_index}
  end

  defp index_module(_index), do: {:error, :invalid_index}

  @spec valid_module?(module(), keyword(pos_integer())) :: boolean()
  defp valid_module?(module, callbacks) do
    Code.ensure_loaded?(module) and
      Enum.all?(callbacks, fn {name, arity} ->
        function_exported?(module, name, arity)
      end)
  end

  @spec normalize_metric(atom()) :: atom()
  defp normalize_metric(:euclidean), do: :l2
  defp normalize_metric(:binary), do: :hamming
  defp normalize_metric(:hnsw), do: :l2
  defp normalize_metric(:dot), do: :inner_product
  defp normalize_metric(:dot_product), do: :inner_product
  defp normalize_metric(metric), do: metric

  @spec metric_code(atom()) :: 0..8
  defp metric_code(:l2), do: 0
  defp metric_code(:l2_squared), do: 1
  defp metric_code(:cosine), do: 2
  defp metric_code(:inner_product), do: 3
  defp metric_code(:negative_inner_product), do: 4
  defp metric_code(:manhattan), do: 5
  defp metric_code(:chebyshev), do: 6
  defp metric_code(:hamming), do: 7
  defp metric_code(:jaccard), do: 8

  @spec default_normalize(atom()) :: :l2 | :none
  defp default_normalize(:cosine), do: :l2
  defp default_normalize(_metric), do: :none
end
