defmodule Vettore.ETSOwner do
  @moduledoc false

  use GenServer

  @type init_arg ::
          {:new, atom(), [term()], [tuple()], pid()} | {:load, Path.t(), pid()}
  @type start_result :: {:ok, {pid(), :ets.tid()}} | {:error, term()}
  @typep state :: %{
           table: :ets.tid(),
           monitor: reference(),
           cleanup: (-> term()) | nil
         }

  @spec start_table(atom(), [term()]) :: start_result()
  def start_table(name, options), do: start_table(name, options, [])

  @spec start_table(atom(), [term()], [tuple()]) :: start_result()
  def start_table(name, options, initial_objects)
      when is_atom(name) and is_list(options) and is_list(initial_objects) do
    start_child({:new, name, options, initial_objects, self()})
  end

  @spec load_table(Path.t()) :: start_result()
  def load_table(path) when is_binary(path) and path != "" do
    start_child({:load, path, self()})
  end

  def load_table(_path), do: {:error, :invalid_snapshot_path}

  @spec close(pid()) :: :ok
  def close(owner) when is_pid(owner) do
    if Process.alive?(owner) and Process.whereis(Vettore.ETSSupervisor) do
      case DynamicSupervisor.terminate_child(Vettore.ETSSupervisor, owner) do
        :ok -> :ok
        {:error, :not_found} -> :ok
      end
    else
      :ok
    end
  end

  @spec alive?(pid()) :: boolean()
  def alive?(owner) when is_pid(owner), do: Process.alive?(owner)
  def alive?(_owner), do: false

  @spec insert(pid(), tuple() | [tuple()]) :: true | {:error, :closed}
  def insert(owner, objects), do: call(owner, {:insert, objects})

  @spec insert_new(pid(), tuple() | [tuple()]) :: boolean() | {:error, :closed}
  def insert_new(owner, objects), do: call(owner, {:insert_new, objects})

  @spec delete(pid(), term()) :: true | {:error, :closed}
  def delete(owner, key), do: call(owner, {:delete, key})

  @spec take(pid(), term()) :: [tuple()] | {:error, :closed}
  def take(owner, key), do: call(owner, {:take, key})

  @spec transaction(pid(), (:ets.tid() -> result)) :: result | {:error, :closed}
        when result: term()
  def transaction(owner, fun) when is_function(fun, 1), do: call(owner, {:transaction, fun})

  @doc false
  @spec on_creator_exit(pid(), (-> term())) :: :ok | {:error, :closed}
  def on_creator_exit(owner, fun) when is_function(fun, 0),
    do: call(owner, {:on_creator_exit, fun})

  @spec drain_and_close(pid()) :: [tuple()] | {:error, :closed}
  def drain_and_close(owner), do: call(owner, :drain_and_close)

  @spec child_spec(init_arg()) :: Supervisor.child_spec()
  def child_spec(init_arg) do
    %{
      id: {__MODULE__, make_ref()},
      start: {__MODULE__, :start_link, [init_arg]},
      restart: :temporary,
      type: :worker
    }
  end

  @doc false
  @spec start_link(init_arg()) :: GenServer.on_start()
  def start_link(init_arg), do: GenServer.start_link(__MODULE__, init_arg)

  @spec init(init_arg()) :: {:ok, state()} | {:stop, term()}
  @impl GenServer
  def init({:new, name, options, initial_objects, creator}) do
    table = :ets.new(name, options)

    if initial_objects != [] do
      true = :ets.insert(table, initial_objects)
    end

    {:ok, initial_state(table, creator)}
  end

  def init({:load, path, creator}) do
    with {:ok, source} <- :ets.file2tab(String.to_charlist(path), verify: true),
         {:ok, table} <- normalize_loaded_table(source) do
      {:ok, initial_state(table, creator)}
    else
      {:error, reason} -> {:stop, reason}
      {:stop, _reason} = stop -> stop
    end
  end

  @spec initial_state(:ets.tid(), pid()) :: state()
  defp initial_state(table, creator) do
    %{table: table, monitor: Process.monitor(creator), cleanup: nil}
  end

  @spec handle_call(term(), GenServer.from(), state()) ::
          {:reply, term(), state()} | {:stop, :normal, [tuple()], state()}
  @impl GenServer
  def handle_call(:table, _from, state), do: {:reply, state.table, state}

  def handle_call({:on_creator_exit, fun}, _from, state),
    do: {:reply, :ok, %{state | cleanup: fun}}

  def handle_call({:insert, objects}, _from, state),
    do: {:reply, :ets.insert(state.table, objects), state}

  def handle_call({:insert_new, objects}, _from, state),
    do: {:reply, :ets.insert_new(state.table, objects), state}

  def handle_call({:delete, key}, _from, state),
    do: {:reply, :ets.delete(state.table, key), state}

  def handle_call({:take, key}, _from, state), do: {:reply, :ets.take(state.table, key), state}

  def handle_call({:transaction, fun}, _from, state) do
    result =
      try do
        fun.(state.table)
      rescue
        exception -> {:error, {:transaction_exception, exception}}
      catch
        kind, reason -> {:error, {:transaction_exception, {kind, reason}}}
      end

    {:reply, result, state}
  end

  def handle_call(:drain_and_close, _from, state) do
    rows = :ets.tab2list(state.table)
    true = :ets.delete(state.table)
    {:stop, :normal, rows, state}
  end

  @spec handle_info(term(), state()) :: {:stop, :normal, state()} | {:noreply, state()}
  @impl GenServer
  def handle_info({:DOWN, ref, :process, _creator, _reason}, %{monitor: ref} = state) do
    if state.cleanup, do: state.cleanup.()
    {:stop, :normal, state}
  end

  def handle_info(_message, state), do: {:noreply, state}

  @spec normalize_loaded_table(:ets.tid()) :: {:ok, :ets.tid()} | {:stop, term()}
  defp normalize_loaded_table(table) do
    case :ets.info(table, :type) do
      :set -> normalize_set_table(table)
      _type -> reject_snapshot_table(table)
    end
  end

  @spec normalize_set_table(:ets.tid()) :: {:ok, :ets.tid()}
  defp normalize_set_table(table) do
    if normalized_table?(table), do: {:ok, table}, else: copy_to_normalized_table(table)
  end

  @spec reject_snapshot_table(:ets.tid()) :: {:stop, :invalid_snapshot_table_type}
  defp reject_snapshot_table(table) do
    true = :ets.delete(table)
    {:stop, :invalid_snapshot_table_type}
  end

  @spec normalized_table?(:ets.tid()) :: boolean()
  defp normalized_table?(table) do
    :ets.info(table, :protection) == :protected and
      :ets.info(table, :read_concurrency) == true and
      :ets.info(table, :write_concurrency) == false and
      :ets.info(table, :named_table) == false and
      :ets.info(table, :keypos) == 1 and
      :ets.info(table, :heir) == :none
  end

  @spec copy_to_normalized_table(:ets.tid()) :: {:ok, :ets.tid()}
  defp copy_to_normalized_table(source) do
    target = :ets.new(:vettore_collection, normalized_table_options(source))

    true =
      :ets.foldl(
        fn object, true -> :ets.insert(target, object) end,
        true,
        source
      )

    true = :ets.delete(source)
    {:ok, target}
  end

  @spec normalized_table_options(:ets.tid()) :: [
          :set | :protected | :compressed | {:read_concurrency, true}
        ]
  defp normalized_table_options(source) do
    options = [:set, :protected, read_concurrency: true]

    if :ets.info(source, :compressed), do: [:compressed | options], else: options
  end

  @spec start_child(term()) :: start_result()
  defp start_child(init_arg) do
    with :ok <- ensure_supervisor_started(),
         {:ok, owner} <-
           DynamicSupervisor.start_child(Vettore.ETSSupervisor, child_spec(init_arg)) do
      {:ok, {owner, GenServer.call(owner, :table, :infinity)}}
    else
      {:error, {reason, _child}} -> {:error, reason}
      {:error, reason} -> {:error, reason}
    end
  end

  @spec ensure_supervisor_started() :: :ok | {:error, term()}
  defp ensure_supervisor_started do
    case Process.whereis(Vettore.ETSSupervisor) do
      pid when is_pid(pid) -> :ok
      nil -> ensure_application_started()
    end
  end

  @spec ensure_application_started() :: :ok | {:error, term()}
  defp ensure_application_started do
    case Application.ensure_all_started(:vettore) do
      {:ok, _apps} -> :ok
      {:error, reason} -> {:error, reason}
    end
  end

  @spec call(pid(), term()) :: term() | {:error, :closed}
  defp call(owner, message) when is_pid(owner) do
    if Process.alive?(owner) do
      GenServer.call(owner, message, :infinity)
    else
      {:error, :closed}
    end
  catch
    :exit, _reason -> {:error, :closed}
  end
end
