defmodule Vettore.Search.Candidates do
  @moduledoc false

  alias Vettore.{Collection, Embedding, Index}
  alias Vettore.Store.ETS

  @doc false
  @spec load(Collection.t()) ::
          {:ok, {[Embedding.t()], Index.revisions()}} | {:error, term()}
  def load(%{store_mod: ETS, store_state: state}) do
    # Funnel and quantized generators share the primary vectors and sign
    # bits. Keep the revision outside the public embedding and snapshot format.
    with {:ok, rows} <- ETS.dense_rows(state) do
      {:ok,
       Enum.map_reduce(rows, %{}, fn {row, revision}, revisions ->
         {row, Map.put(revisions, row.id, revision)}
       end)}
    end
  end

  def load(collection) do
    with {:ok, records} <- collection.store_mod.all(collection.store_state) do
      {:ok, {records, nil}}
    end
  end

  @doc false
  @spec materialize(Collection.t(), [Embedding.t()], Index.revisions()) ::
          {:ok, [Embedding.t()]} | {:error, term()}
  def materialize(_collection, records, nil), do: {:ok, records}

  def materialize(%{store_state: state}, selected, revisions) do
    # Constrain the entire hybrid union to the versions seen during the scan.
    Enum.reduce_while(selected, {:ok, []}, fn %{id: id}, {:ok, acc} ->
      with {:ok, revision} <- Map.fetch(revisions, id),
           {:ok, record} <- ETS.fetch_revision(state, id, revision) do
        {:cont, {:ok, [record | acc]}}
      else
        :error -> {:cont, {:ok, acc}}
        {:error, :not_found} -> {:cont, {:ok, acc}}
        {:error, _reason} = error -> {:halt, error}
      end
    end)
    |> case do
      {:ok, records} -> {:ok, Enum.reverse(records)}
      {:error, reason} -> {:error, reason}
    end
  end
end
