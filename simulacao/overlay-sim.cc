/* =============================================================================
 * overlay-sim.cc
 * -----------------------------------------------------------------------------
 * Overlay routing com selecao de rota por Algoritmo de Otimização,
 * executando sobre a topologia BRITE.
 *
 * TOPOLOGIA
 *   [cliente]-[rotDom]-[agregIsp]--(NUCLEO BRITE: 1000 roteadores)--[torDC]-[servidor]
 *                                       |          |
 *                                    [PoP1]      [PoP2]     (folhas de 1 hop)
 *
 * CAMINHOS DISPUTADOS PELO AG
 *   Direct : cliente -> nucleo -> servidor
 *   Relay1 : cliente -> nucleo -> PoP1 -> nucleo -> servidor
 *   Relay2 : cliente -> nucleo -> PoP2 -> nucleo -> servidor
 *
 * EXECUCAO
 *   ./ns3 run "overlay-sim --simTime=80"
 *
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/applications-module.h"
#include "ns3/error-model.h"
#include "ns3/traffic-control-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/brite-module.h"
#include "ns3/internet-apps-module.h"
#include "ns3/nix-vector-routing-module.h"

#include "<caminho-para>/topologia-indices-final.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace ns3;
NS_LOG_COMPONENT_DEFINE("ExitLagBrite");

enum class PacketType : uint8_t { PROBE = 0, PROBE_ACK = 1, DATA = 2,
                                  DATA_ACK = 3 };

class ProbeHeader : public Header
{
public:
    static constexpr uint32_t SIZE = 4 + 8 + 1 + 1;   // 14 bytes

    ProbeHeader() = default;

    static ProbeHeader MakeProbe(uint32_t sequence, uint64_t sendTimeNs,
                                 uint8_t pathId)
    { ProbeHeader header; header.m_sequence=sequence;
      header.m_sendTimeNs=sendTimeNs; header.m_pathId=pathId;
      header.m_type=PacketType::PROBE; return header; }

    static ProbeHeader MakeProbeAck(const ProbeHeader& probe)
    { ProbeHeader header; header.m_sequence=probe.m_sequence;
      header.m_sendTimeNs=probe.m_sendTimeNs; header.m_pathId=probe.m_pathId;
      header.m_type=PacketType::PROBE_ACK; return header; }

    static ProbeHeader MakeData(uint32_t sequence, uint64_t sendTimeNs,
                                uint8_t pathId)
    { ProbeHeader header; header.m_sequence=sequence;
      header.m_sendTimeNs=sendTimeNs; header.m_pathId=pathId;
      header.m_type=PacketType::DATA; return header; }

    static ProbeHeader MakeDataAck(const ProbeHeader& data)
    { ProbeHeader header; header.m_sequence=data.m_sequence;
      header.m_sendTimeNs=data.m_sendTimeNs; header.m_pathId=data.m_pathId;
      header.m_type=PacketType::DATA_ACK; return header; }

    uint32_t   GetSequence()   const { return m_sequence;   }
    uint64_t   GetSendTimeNs() const { return m_sendTimeNs; }
    uint8_t    GetPathId()     const { return m_pathId;     }
    PacketType GetType()       const { return m_type;       }

    static TypeId GetTypeId() {
        static TypeId typeId = TypeId("ns3::ProbeHeader")
            .SetParent<Header>()
            .AddConstructor<ProbeHeader>();
        return typeId;
    }
    TypeId GetInstanceTypeId() const override { return GetTypeId(); }
    uint32_t GetSerializedSize() const override { return SIZE; }

    void Serialize(Buffer::Iterator iterator) const override {
        iterator.WriteHtonU32(m_sequence);
        iterator.WriteHtonU64(m_sendTimeNs);
        iterator.WriteU8(m_pathId);
        iterator.WriteU8(static_cast<uint8_t>(m_type));
    }
    uint32_t Deserialize(Buffer::Iterator iterator) override {
        m_sequence   = iterator.ReadNtohU32();
        m_sendTimeNs = iterator.ReadNtohU64();
        m_pathId     = iterator.ReadU8();
        m_type       = static_cast<PacketType>(iterator.ReadU8());
        return SIZE;
    }
    void Print(std::ostream& stream) const override {
        stream << "tipo=" << (int)static_cast<uint8_t>(m_type)
               << " seq=" << m_sequence << " path=" << (int)m_pathId
               << " sendTime=" << m_sendTimeNs;
    }

private:
    uint32_t   m_sequence{0};
    uint64_t   m_sendTimeNs{0};
    uint8_t    m_pathId{0};
    PacketType m_type{PacketType::PROBE};
};

static const uint32_t HEADER_SIZE = ProbeHeader::SIZE;

static constexpr uint32_t RESPONSE_PAYLOAD_MAX = 1400;
static uint32_t g_responsePayloadBytes = 50;

struct ProbeSample {
    double roundTripMs = 9999.0;
    double jitterMs    = 0.0;
    double lossRate    = 0.0;
    bool   valid       = false;
};

struct ProbeRound {
    std::vector<ProbeSample> paths;
    uint8_t myopicBaseline = 0;
};

struct GaConfig {
    int    popSize;
    int    generations;
    int    histWindow;
    double mutProb;
    double mutSigma;
    int    tournK;
    double switchPenaltyMs;
    uint32_t rngSeed;
    double tailWeight;      // 0 = so media, 1 = so p95
    double lossPenaltyMs;   // ms equivalentes por 100% de perda
    double jitterPenaltyMs;
    double immigrantFrac;

    GaConfig()
        : popSize(20), generations(15), histWindow(8),
          mutProb(0.20), mutSigma(0.10), tournK(3),
          switchPenaltyMs(15.0), rngSeed(42),
          tailWeight(0.70), lossPenaltyMs(300.0), jitterPenaltyMs(1.0),
          immigrantFrac(0.20) {}
};

static const int GENE_COUNT = 3;

class GeneticPathSelector {
public:

    struct Individual {
        std::array<double, GENE_COUNT> weights{{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}};
        double hyst       = 0.0;
        double fitness    = 0.0;
        int    generation = 0;

        void Normalize() {
            double total = 0;
            for (auto weight : weights) total += weight;
            if (total > 1e-9) { for (auto& weight : weights) weight /= total; }
            else           { weights.fill(1.0 / GENE_COUNT); }
            if (hyst < 0.0)  hyst = 0.0;
            if (hyst > 1.0)  hyst = 1.0;   // teto: 1 score = metrica saturada
        }

        std::string ToString() const {
            std::ostringstream stream;
            stream << std::fixed << std::setprecision(4)
               << weights[0] << "," << weights[1] << "," << weights[2]
               << "," << hyst << "," << fitness;
            return stream.str();
        }
    };

    explicit GeneticPathSelector(uint8_t numPaths)
        : GeneticPathSelector(numPaths, GaConfig()) {}

    GeneticPathSelector(uint8_t numPaths, GaConfig cfg)
        : m_numPaths(numPaths), m_config(cfg), m_randomEngine(cfg.rngSeed)
    {
        SeedPopulation();
        m_best = m_population[0];
    }

    void AddRound(const ProbeRound& round, int currentPath = -1) {
        m_currentPath = currentPath;
        m_history.push_back(round);
        if ((int)m_history.size() > m_config.histWindow)
            m_history.pop_front();
        if ((int)m_history.size() >= 2)
            for (int generation = 0; generation < m_config.generations; generation++) Evolve();
    }

    uint8_t Select(const std::vector<ProbeSample>& samples, int currentPath) const {
        if ((int)m_history.size() < 2) return GreedySelect(samples);
        return ChoosePath(m_best, samples, currentPath);
    }

    uint8_t ChoosePath(const Individual& individual,
                    const std::vector<ProbeSample>& samples, int currentPath) const {
        int bestIndex = -1;
        int pathCount = std::min<int>(m_numPaths, (int)samples.size());
        for (int index = 0; index < pathCount; index++) {
            if (!samples[index].valid) continue;
            if (bestIndex < 0) { bestIndex = index; continue; }
            double scoreCandidate = Score(individual, samples[index]);
            double scoreBest      = Score(individual, samples[bestIndex]);

            if (scoreCandidate < scoreBest - SCORE_EPSILON
                || (std::abs(scoreCandidate - scoreBest) <= SCORE_EPSILON
                    && samples[index].roundTripMs < samples[bestIndex].roundTripMs))
                bestIndex = index;
        }
        if (bestIndex < 0) return (currentPath >= 0) ? (uint8_t)currentPath : 0;

        bool currentIsUsable = currentPath >= 0 && currentPath < pathCount && samples[currentPath].valid;
        if (currentIsUsable && Score(individual, samples[currentPath]) <= Score(individual, samples[bestIndex]) + individual.hyst)
            return (uint8_t)currentPath;
        return (uint8_t)bestIndex;
    }

    const Individual& Best()      const { return m_best;       }
    int               Generation()const { return m_generation; }

    uint8_t GreedySelect(const std::vector<ProbeSample>& samples,
                         int currentPath = -1,
                         double hysteresisMs = 0.0) const {
        double bestCost = 1e9;
        uint8_t bestPath = 0;
        for (uint8_t index = 0; index < m_numPaths; index++) {
            if (index >= (uint8_t)samples.size()) break;
            if (!samples[index].valid) continue;
            double cost = GreedyCost(samples[index]);
            if (cost < bestCost - COST_EPSILON_MS
                || (std::abs(cost - bestCost) <= COST_EPSILON_MS
                    && samples[index].roundTripMs < samples[bestPath].roundTripMs)) {
                bestCost = cost; bestPath = index;
            }
        }

        if (hysteresisMs > 0.0 && currentPath >= 0
            && currentPath < (int)samples.size() && samples[currentPath].valid
            && GreedyCost(samples[currentPath]) <= bestCost + hysteresisMs)
            return (uint8_t)currentPath;

        return bestPath;
    }

    double GreedyCost(const ProbeSample& sample) const {
        return sample.roundTripMs
             + m_config.jitterPenaltyMs * sample.jitterMs
             + m_config.lossPenaltyMs    * sample.lossRate;
    }

private:

    void SeedPopulation() {
        std::uniform_real_distribution<double> uniform(0, 1);
        m_population.resize(m_config.popSize);

        struct Seed { int index; std::array<double,GENE_COUNT> weights; };
        Seed seeds[] = {
            {0, {{1.0,  0.0,  0.0 }}},   // so tempo de ida e volta
            {1, {{0.0,  1.0,  0.0 }}},   // so jitter
            {2, {{0.0,  0.0,  1.0 }}},   // so perda
            {3, {{0.5,  0.5,  0.0 }}},   // estabilidade, ignora perda
            {4, {{0.5,  0.3,  0.2 }}},
            {5, {{1.0/3, 1.0/3, 1.0/3}}},
            {6, {{0.4,  0.1,  0.5 }}},   // perda pesada
            {7, {{0.3,  0.3,  0.4 }}},
        };
        for (const auto& seed : seeds) {
            if (seed.index < m_config.popSize)
                m_population[seed.index].weights = seed.weights;
        }
        int startRandom = std::min(8, m_config.popSize);
        for (int index = startRandom; index < m_config.popSize; index++)
            for (auto& weight : m_population[index].weights) weight = uniform(m_randomEngine);

        for (int index = 0; index < m_config.popSize; index++)
            m_population[index].hyst = (index % 2 == 0) ? 0.0 : 0.30 * uniform(m_randomEngine);
        for (auto& individual : m_population) individual.Normalize();
    }

    void Evolve() {
        for (auto& individual : m_population)
            individual.fitness = Fitness(individual);

        m_best = *std::max_element(m_population.begin(), m_population.end(),
            [](const Individual& first, const Individual& second)
            { return first.fitness < second.fitness; });
        m_best.generation = m_generation;
        std::sort(m_population.begin(), m_population.end(),
            [](const Individual& first, const Individual& second)
            { return first.fitness > second.fitness; });
        std::vector<Individual> next;
        next.push_back(m_population[0]);
        if (m_config.popSize > 1) next.push_back(m_population[1]);

        int immigrantCount = (int)(m_config.popSize * m_config.immigrantFrac);
        int childCount = m_config.popSize - (int)next.size() - immigrantCount;
        for (int childIndex = 0; childIndex < childCount; childIndex++) {
            Individual child = Crossover(Tournament(), Tournament());
            child = Mutate(child);
            child.Normalize();
            next.push_back(child);
        }
        std::uniform_real_distribution<double> uniform(0, 1);
        while ((int)next.size() < m_config.popSize) {
            Individual immigrant;
            for (auto& weight : immigrant.weights) weight = uniform(m_randomEngine);

            immigrant.hyst = uniform(m_randomEngine) * 0.8;
            immigrant.Normalize();
            next.push_back(immigrant);
        }
        m_population = std::move(next);
        m_generation++;
    }

    static double Percentile(std::vector<double> values, double quantile) {
        if (values.empty()) return 0.0;
        std::sort(values.begin(), values.end());
        double position = quantile * (values.size() - 1);
        std::size_t lowerIndex = (std::size_t)position;
        double fraction = position - lowerIndex;
        if (lowerIndex + 1 < values.size()) return values[lowerIndex] * (1 - fraction) + values[lowerIndex+1] * fraction;
        return values.back();
    }

    double SequenceCost(const std::vector<double>& roundTrips,
                            const std::vector<double>& jitters,
                            const std::vector<double>& losses,
                            int switches) const {
        if (roundTrips.empty()) return 1e9;

        double roundTripSum = 0.0;
        for (double value : roundTrips) roundTripSum += value;
        double roundTripMean = roundTripSum / roundTrips.size();
        double roundTripP95  = Percentile(roundTrips, 0.95);
        double delayTerm = (1.0 - m_config.tailWeight) * roundTripMean
                         + m_config.tailWeight * roundTripP95;

        double jitterSum = 0.0;
        for (double value : jitters) jitterSum += value;
        double jitterMean = jitters.empty() ? 0.0 : jitterSum / jitters.size();

        double lossSum = 0.0;
        for (double value : losses) lossSum += value;
        double lossMean = losses.empty() ? 0.0 : lossSum / losses.size();

        double switchTerm = m_config.switchPenaltyMs
                          * (double)switches / (double)roundTrips.size();

        return delayTerm
             + m_config.jitterPenaltyMs * jitterMean
             + m_config.lossPenaltyMs    * lossMean
             + switchTerm;
    }

    double IndividualCost(const Individual& individual) const {
        std::vector<double> roundTrips, jitters, losses;
        int previousPath = m_currentPath, switches = 0;
        for (std::size_t index = 0; index + 1 < m_history.size(); index++) {
            const auto& decisionRound = m_history[index];      // decide com ESTA amostra
            const auto& paidRound     = m_history[index + 1];  // paga o que veio DEPOIS
            uint8_t selected = ChoosePath(individual, decisionRound.paths, previousPath);
            if (selected >= (uint8_t)paidRound.paths.size()
                || !paidRound.paths[selected].valid)
                continue;
            roundTrips.push_back(paidRound.paths[selected].roundTripMs);
            jitters.push_back(paidRound.paths[selected].jitterMs);
            losses.push_back(paidRound.paths[selected].lossRate);
            if (previousPath >= 0 && selected != (uint8_t)previousPath) switches++;
            previousPath = (int)selected;
        }
        return SequenceCost(roundTrips, jitters, losses, switches);
    }

    double Fitness(const Individual& individual) const {
        if (m_history.empty()) return 0.0;
        return -IndividualCost(individual);   // menor custo = maior fitness
    }

    Individual Tournament() {
        std::uniform_int_distribution<int> uniform(0, (int)m_population.size() - 1);
        Individual best = m_population[uniform(m_randomEngine)];
        for (int index = 1; index < m_config.tournK; index++) {
            const Individual& candidate = m_population[uniform(m_randomEngine)];
            if (candidate.fitness > best.fitness) best = candidate;
        }
        return best;
    }

    Individual Crossover(const Individual& firstParent, const Individual& secondParent) {
        std::bernoulli_distribution coinFlip(0.5);
        Individual child;
        for (int index = 0; index < GENE_COUNT; index++)
            child.weights[index] = coinFlip(m_randomEngine) ? firstParent.weights[index] : secondParent.weights[index];
        child.hyst = coinFlip(m_randomEngine) ? firstParent.hyst : secondParent.hyst;
        return child;
    }

    Individual Mutate(const Individual& individual) {
        std::uniform_real_distribution<double> uniform(0, 1);
        std::uniform_real_distribution<double> step(-m_config.mutSigma,
                                                     m_config.mutSigma);
        Individual child = individual;
        for (int index = 0; index < GENE_COUNT; index++)
            if (uniform(m_randomEngine) < m_config.mutProb)
                child.weights[index] = std::max(0.0, child.weights[index] + step(m_randomEngine));
        if (uniform(m_randomEngine) < m_config.mutProb)
            child.hyst = std::max(0.0, child.hyst + step(m_randomEngine));
        return child;
    }

    static constexpr double SCALE_ROUND_TRIP = 200.0;   // ms
    static constexpr double SCALE_JITTER     = 200.0;   // ms
    static constexpr double SCALE_LOSS       =   0.20;  // fracao [0,1]

    static constexpr double SCORE_EPSILON   = 1e-9;
    static constexpr double COST_EPSILON_MS = 1e-9;

    double Score(const Individual& individual, const ProbeSample& sample) const {
        return individual.weights[0] * sample.roundTripMs / SCALE_ROUND_TRIP
             + individual.weights[1] * sample.jitterMs    / SCALE_JITTER
             + individual.weights[2] * sample.lossRate    / SCALE_LOSS;
    }

    uint8_t                 m_numPaths;
    GaConfig                m_config;
    std::vector<Individual> m_population;
    std::deque<ProbeRound>  m_history;
    Individual              m_best;
    int                     m_currentPath{-1};
    int                     m_generation{0};
    std::mt19937            m_randomEngine;
};

class OverlayServer : public Application {
public:
    static TypeId GetTypeId();
    OverlayServer() : m_port(0) {}
    virtual ~OverlayServer() noexcept {}

    void Setup(uint16_t port, const std::string& csv)
    { m_port = port; m_csvFilePath = csv; }

    uint32_t GetReceived() const { return m_recv; }
    uint32_t GetResponsesSent() const { return m_responsesSent; }
    const std::map<uint8_t,uint32_t>& WinsByPath() const { return m_packetsPerPath; }

private:
    void StartApplication() override {
        m_socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
        m_socket->Bind(InetSocketAddress(Ipv4Address::GetAny(), m_port));
        m_socket->SetRecvCallback(MakeCallback(&OverlayServer::HandleRead, this));
        m_csv = std::make_unique<std::ofstream>(m_csvFilePath);
        *m_csv << "time_s,seq,path_id,owd_ms\n";
    }
    void StopApplication() override {
        if (m_socket) { m_socket->Close(); m_socket = nullptr; }
        m_csv.reset();
    }
    void HandleRead(Ptr<Socket> socket) {
        Ptr<Packet> packet; Address from;
        while ((packet = socket->RecvFrom(from))) {
            if (packet->GetSize() < HEADER_SIZE) continue;
            ProbeHeader header; packet->RemoveHeader(header);
            PacketType type = header.GetType();

            if (type == PacketType::PROBE) {
                Ptr<Packet> ack = Create<Packet>();
                ack->AddHeader(ProbeHeader::MakeProbeAck(header));
                socket->SendTo(ack, 0, from);
            } else if (type == PacketType::DATA) {
                uint32_t sequence = header.GetSequence();
                uint8_t  pathId   = header.GetPathId();
                double forwardDelayMs =
                    (Simulator::Now().GetNanoSeconds() - header.GetSendTimeNs()) / 1e6;
                m_recv++; m_packetsPerPath[pathId]++;
                *m_csv << std::fixed << std::setprecision(6)
                       << Simulator::Now().GetSeconds()
                       << "," << sequence << "," << (int)pathId
                       << "," << std::setprecision(4) << forwardDelayMs << "\n";

                const uint32_t responseBytes =
                    std::min(g_responsePayloadBytes, RESPONSE_PAYLOAD_MAX);
                Ptr<Packet> response = Create<Packet>(responseBytes);
                response->AddHeader(ProbeHeader::MakeDataAck(header));
                socket->SendTo(response, 0, from);
                m_responsesSent++;
            }
        }
    }

    Ptr<Socket>  m_socket;
    uint16_t     m_port;
    std::string  m_csvFilePath;
    std::unique_ptr<std::ofstream> m_csv;
    std::map<uint8_t,uint32_t> m_packetsPerPath;
    uint32_t m_recv{0};
    uint32_t m_responsesSent{0};
};

NS_OBJECT_ENSURE_REGISTERED(OverlayServer);
TypeId OverlayServer::GetTypeId() {
    static TypeId tid = TypeId("OverlayServer")
        .SetParent<Application>().AddConstructor<OverlayServer>();
    return tid;
}

class OverlayRelay : public Application {
public:
    static TypeId GetTypeId();
    OverlayRelay() : m_port(0), m_serverPort(0) {}
    virtual ~OverlayRelay() noexcept {}

    void Setup(const std::string& name, uint16_t port,
               Ipv4Address serverAddress, uint16_t serverPortNumber)
    { m_name = name; m_port = port; m_serverAddr = serverAddress; m_serverPort = serverPortNumber; }

    uint32_t GetProbesForwarded()  const { return m_probesForwarded; }
    uint32_t GetDataForwarded()    const { return m_dataForwarded;   }
    uint32_t GetDataAcksForwarded() const { return m_dataAcksForwarded; }
    uint32_t GetClients()    const { return (uint32_t)m_clientToServerSocket.size(); }
    const std::string& Name() const { return m_name; }

private:
    void StartApplication() override {
        m_recv = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
        m_recv->Bind(InetSocketAddress(Ipv4Address::GetAny(), m_port));
        m_recv->SetRecvCallback(MakeCallback(&OverlayRelay::HandleFromClient, this));
    }
    void StopApplication() override {
        if (m_recv) { m_recv->Close(); m_recv = nullptr; }
        for (auto& entry : m_clientToServerSocket)
            if (entry.second) entry.second->Close();
        m_clientToServerSocket.clear();
        m_serverSocketToClient.clear();
    }

    Ptr<Socket> GetOrCreateServerSocket(const Address& client) {
        auto it = m_clientToServerSocket.find(client);
        if (it != m_clientToServerSocket.end()) return it->second;

        Ptr<Socket> serverSocket = Socket::CreateSocket(GetNode(),
                                               UdpSocketFactory::GetTypeId());
        serverSocket->Connect(InetSocketAddress(m_serverAddr, m_serverPort));
        serverSocket->SetRecvCallback(MakeCallback(&OverlayRelay::HandleFromServer, this));
        m_clientToServerSocket[client] = serverSocket;
        m_serverSocketToClient[serverSocket]    = client;
        return serverSocket;
    }

    void HandleFromClient(Ptr<Socket> socket) {
        Ptr<Packet> packet; Address from;
        while ((packet = socket->RecvFrom(from))) {
            if (packet->GetSize() < HEADER_SIZE) continue;
            ProbeHeader header; packet->PeekHeader(header);   // Peek: o pacote e repassado
            PacketType type = header.GetType();
            Ptr<Socket> serverSocket = GetOrCreateServerSocket(from);
            if (type == PacketType::PROBE) { serverSocket->Send(packet->Copy()); m_probesForwarded++; }
            else if (type == PacketType::DATA) { serverSocket->Send(packet->Copy()); m_dataForwarded++; }
        }
    }

    void HandleFromServer(Ptr<Socket> socket) {
        auto reverseEntry = m_serverSocketToClient.find(socket);
        if (reverseEntry == m_serverSocketToClient.end()) return;
        const Address& client = reverseEntry->second;

        Ptr<Packet> packet; Address from;
        while ((packet = socket->RecvFrom(from))) {
            if (packet->GetSize() < HEADER_SIZE) continue;
            ProbeHeader header; packet->PeekHeader(header);   // Peek: o pacote e repassado
            PacketType type = header.GetType();

            if (type != PacketType::PROBE_ACK && type != PacketType::DATA_ACK)
                continue;
            if (type == PacketType::DATA_ACK) 
                m_dataAcksForwarded++;

            m_recv->SendTo(packet->Copy(), 0, client);
        }
    }

    Ptr<Socket>  m_recv;
    std::string  m_name;
    uint16_t     m_port;
    Ipv4Address  m_serverAddr;
    uint16_t     m_serverPort;

    std::map<Address, Ptr<Socket>> m_clientToServerSocket;
    std::map<Ptr<Socket>, Address> m_serverSocketToClient;

    uint32_t     m_probesForwarded{0}, m_dataForwarded{0}, m_dataAcksForwarded{0};
};

NS_OBJECT_ENSURE_REGISTERED(OverlayRelay);
TypeId OverlayRelay::GetTypeId() {
    static TypeId tid = TypeId("OverlayRelay")
        .SetParent<Application>().AddConstructor<OverlayRelay>();
    return tid;
}

struct PathInfo {
    std::string name;
    Ipv4Address dstAddr;
    uint16_t    dstPort;

    double smoothedRoundTripMs {9999.0};
    double smoothedJitterMs    {0.0};
    double previousRoundTripMs {0.0};
    bool   hasSample           {false};

    double  lossRate         {0.0};
    bool    lastProbeSent     {false};
    bool    lastProbeReceived {false};

    uint32_t missedProbes {0};

    uint32_t probesSent {0};
    uint32_t probesRecv {0};
    uint32_t dataSent   {0};
    uint32_t dataRecv   {0};   // respostas do servidor que voltaram por aqui

    std::map<uint32_t, Time> inFlight;

    static constexpr uint32_t MAX_MISSED_PROBES = 4;

    ProbeSample ToSample() const {
        ProbeSample sample;
        sample.roundTripMs = smoothedRoundTripMs;
        sample.jitterMs    = smoothedJitterMs;
        sample.lossRate    = lossRate;
        sample.valid       = hasSample && missedProbes < MAX_MISSED_PROBES;
        return sample;
    }
};

enum class Policy { DIRECT, STATIC, GREEDY, GREEDY_H, AG };

static Policy PolicyFromText(const std::string& text) {
    if (text == "direct")   return Policy::DIRECT;
    if (text == "static")   return Policy::STATIC;
    if (text == "greedy")   return Policy::GREEDY;
    if (text == "greedy-h") return Policy::GREEDY_H;
    if (text == "ga")       return Policy::AG;

    NS_ABORT_MSG("--policy desconhecida: '" << text
                 << "' (use direct|static|greedy|greedy-h|ga)");
    return Policy::AG;
}

static const char* PolicyToText(Policy policy) {
    switch (policy) {
        case Policy::DIRECT:   return "direct";
        case Policy::STATIC:   return "static";
        case Policy::GREEDY:   return "greedy";
        case Policy::GREEDY_H: return "greedy-h";
        default:               return "ga";
    }
}

class OverlayClient : public Application {
public:
    static TypeId GetTypeId();
    OverlayClient();
    virtual ~OverlayClient() noexcept {}

    void AddPath(const std::string& name, Ipv4Address destinationAddress,
                 uint16_t destinationPort);
    void SetProbeInterval(Time interval) { m_probeInterval = interval; }
    void SetPolicy(Policy policy, uint8_t fixedPath = 1) {
        m_policy = policy; m_fixedPath = fixedPath;

        if (policy == Policy::STATIC) m_activePath = fixedPath;
    }
    void SetDataInterval (Time interval) { m_dataInterval  = interval; }
    /* Limiar da politica greedy-h, em ms de custo
     * (rtt + P_J * jitter + P_L * perda). */
    void SetGreedyHysteresis(double hysteresisMs) { m_greedyHysteresisMs = hysteresisMs; }
    /* Instante em que o cliente PARA DE ENVIAR, antes de parar de receber. */
    void SetStopSendingAt(double seconds) { m_stopSendingAtS = seconds; }

    void SetGaConfig(const GaConfig& cfg) {
        m_gaCfg    = cfg;
        m_gaInited = true;
        m_ga       = GeneticPathSelector(
            static_cast<uint8_t>(m_paths.size()), cfg);
    }

    void OpenCsvFiles(const std::string& probesFile,
                      const std::string& switchesFile,
                      const std::string& gaFile,
                      const std::string& dataFile);
    void PrintFinalStats() const;

private:
    void StartApplication() override;
    void StopApplication()  override;
    void DoProbe   ();
    void DoSendData();
    void HandleRead(Ptr<Socket> socket);
    void HandleDataAck(const ProbeHeader& header);
    void SelectBestPath();
    ProbeRound BuildProbeRound() const;

    static const uint16_t  LISTEN_PORT   = 9000;
    static constexpr uint32_t PROBE_PAYLOAD = 0;
    static constexpr uint32_t GAME_PAYLOAD  = 50;
    static constexpr double EWMA_ALPHA   = 0.25;
    static constexpr double LOSS_ALPHA   = 0.30;
    static constexpr double JITTER_ALPHA = 0.25;

    Ptr<Socket>            m_socket;
    std::vector<PathInfo>  m_paths;
    Time                   m_probeInterval{MilliSeconds(500)};
    Time                   m_dataInterval {MilliSeconds(50)};
    uint32_t               m_probeSeq     {0};
    uint32_t               m_dataSeq      {0};
    uint8_t                m_activePath   {0};
    Policy               m_policy     {Policy::AG};
    uint8_t                m_fixedPath  {1};   // usado por ESTATICO
    double                 m_greedyHysteresisMs {15.0};  // usado por GREEDY_H
    double                 m_stopSendingAtS  {0.0};        // 0 = sem dreno
    EventId                m_probeEvent;
    EventId                m_dataEvent;
    uint32_t               m_totalData    {0};
    uint32_t               m_switchCount     {0};
    uint32_t               m_roundCount   {0};

    GeneticPathSelector    m_ga;
    GaConfig               m_gaCfg;
    bool                   m_gaInited     {false};

    uint32_t               m_gaAgreeGreedy{0};
    uint32_t               m_gaAgreeBaseline{0};
    uint32_t               m_gaSelectCalls{0};

    std::vector<double>    m_cpuAg;

    int                    m_previousGreedyPath   {-1};
    uint32_t               m_greedySwitchCount{0};
    double                 m_accumulatedCostGa   {0.0};   // custo do caminho ativo
    double                 m_accumulatedCostGreedy{0.0};
    uint32_t               m_totalDataRecv{0};
    uint64_t               m_lastDataAckTimeNs{0};
    double                 m_smoothedDataRttMs     {0.0};
    double                 m_smoothedDataJitterMs   {0.0};
    double                 m_previousDataRttMs {0.0};
    bool                   m_hasDataRttSample   {false};

    std::unique_ptr<std::ofstream> m_csvProbes;
    std::unique_ptr<std::ofstream> m_csvSwitches;
    std::unique_ptr<std::ofstream> m_csvGa;
    std::unique_ptr<std::ofstream> m_csvData;
};

OverlayClient::OverlayClient()
    : m_ga(0) {}

void OverlayClient::AddPath(const std::string& name,
                            Ipv4Address destinationAddress,
                            uint16_t destinationPort) {
    PathInfo path;
    path.name = name;
    path.dstAddr = destinationAddress;
    path.dstPort = destinationPort;
    m_paths.push_back(path);
}

void OverlayClient::OpenCsvFiles(const std::string& probesFile,
                                  const std::string& switchesFile,
                                  const std::string& gaFile,
                                  const std::string& dataFile) {
    m_csvProbes = std::make_unique<std::ofstream>(probesFile);
    *m_csvProbes << "time_s,path_id,path_name,seq,"
                    "rtt_ms,srtt_ms,jitter_ms,loss_rate\n";
    m_csvSwitches = std::make_unique<std::ofstream>(switchesFile);
    *m_csvSwitches << "time_s,from_path,to_path,cost_from,cost_to\n";
    m_csvGa = std::make_unique<std::ofstream>(gaFile);
    *m_csvGa << "time_s,generation,ga_path,greedy_path,baseline_path,"
                "fitness,w_rtt,w_jitter,w_loss,hysteresis\n";
    m_csvData = std::make_unique<std::ofstream>(dataFile);
    *m_csvData << "time_s,seq,path_id,path_name,"
                  "rtt_ms,gap_ms,srtt_ms,jitter_ms\n";
}

void OverlayClient::StartApplication() {
    if (!m_gaInited)
        m_ga = GeneticPathSelector(static_cast<uint8_t>(m_paths.size()));

    m_socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
    m_socket->Bind(InetSocketAddress(Ipv4Address::GetAny(), LISTEN_PORT));
    m_socket->SetRecvCallback(MakeCallback(&OverlayClient::HandleRead, this));
    NS_LOG_INFO("[Client] " << m_paths.size() << " caminhos, AG ativo");
    m_probeEvent = Simulator::Schedule(m_probeInterval,
                                       &OverlayClient::DoProbe, this);
    m_dataEvent  = Simulator::Schedule(m_dataInterval,
                                       &OverlayClient::DoSendData, this);
}

void OverlayClient::StopApplication() {
    Simulator::Cancel(m_probeEvent);
    Simulator::Cancel(m_dataEvent);
    if (m_socket) { m_socket->Close(); m_socket = nullptr; }
    m_csvProbes.reset();
    m_csvSwitches.reset();
    m_csvGa.reset();
    m_csvData.reset();
    PrintFinalStats();
}

void OverlayClient::DoProbe() {
    double nowS = Simulator::Now().GetSeconds();

    if (m_roundCount > 0) {
        int64_t limiteNs = Simulator::Now().GetNanoSeconds()
                         - 4 * m_probeInterval.GetNanoSeconds();
        for (auto& path : m_paths) {
            bool lost = path.lastProbeSent && !path.lastProbeReceived;
            path.lossRate = LOSS_ALPHA * (lost ? 1.0 : 0.0)
                        + (1.0 - LOSS_ALPHA) * path.lossRate;

            if (lost) path.missedProbes++;

            for (auto it = path.inFlight.begin(); it != path.inFlight.end(); ) {
                if (it->second.GetNanoSeconds() < limiteNs)
                    it = path.inFlight.erase(it);
                else
                    ++it;
            }
        }

        ProbeRound round = BuildProbeRound();

        auto cpuStart = std::chrono::steady_clock::now();
        m_ga.AddRound(round, (int)m_activePath);
        double usoUs = std::chrono::duration<double, std::micro>(
                           std::chrono::steady_clock::now() - cpuStart).count();
        m_cpuAg.push_back(usoUs);

        SelectBestPath();

        if (m_csvGa) {
            std::vector<ProbeSample> samples;
            for (auto& path : m_paths) samples.push_back(path.ToSample());
            uint8_t gaPath     = m_activePath;
            uint8_t greedyPath = m_ga.GreedySelect(samples);
            uint8_t baselinePath = round.myopicBaseline;
            const auto& best   = m_ga.Best();

            *m_csvGa << std::fixed << std::setprecision(6) << nowS
                     << "," << m_ga.Generation()
                     << "," << (int)gaPath
                     << "," << (int)greedyPath
                     << "," << (int)baselinePath
                     << "," << std::setprecision(4) << best.fitness
                     << "," << best.weights[0]
                     << "," << best.weights[1]
                     << "," << best.weights[2]
                     << "," << best.hyst << "\n";

            if (gaPath == greedyPath) m_gaAgreeGreedy++;
            if (gaPath == baselinePath) m_gaAgreeBaseline++;
            m_gaSelectCalls++;

            auto costOf = [this](const ProbeSample& sample) {
                return sample.valid
                     ? sample.roundTripMs
                       + m_gaCfg.jitterPenaltyMs * sample.jitterMs
                       + m_gaCfg.lossPenaltyMs    * sample.lossRate
                     : 1e6;
            };
            m_accumulatedCostGa += costOf(samples[gaPath]);
            m_accumulatedCostGreedy += costOf(samples[greedyPath]);
            if (m_previousGreedyPath >= 0 && greedyPath != (uint8_t)m_previousGreedyPath) {
                m_greedySwitchCount++;
                m_accumulatedCostGreedy += m_gaCfg.switchPenaltyMs;
            }
            m_previousGreedyPath = (int)greedyPath;
        }
    }

    uint64_t nowNs = Simulator::Now().GetNanoSeconds();

    for (uint8_t index = 0; index < (uint8_t)m_paths.size(); index++) {
        m_paths[index].lastProbeSent     = true;
        m_paths[index].lastProbeReceived = false;

        uint32_t seq = m_probeSeq++;
        Ptr<Packet> packet = Create<Packet>(PROBE_PAYLOAD);
        packet->AddHeader(ProbeHeader::MakeProbe(seq, nowNs, index));
        m_socket->SendTo(packet, 0,
            InetSocketAddress(m_paths[index].dstAddr, m_paths[index].dstPort));
        m_paths[index].probesSent++;
        m_paths[index].inFlight[seq] = Simulator::Now();
    }

    m_roundCount++;
    m_probeEvent = Simulator::Schedule(m_probeInterval,
                                       &OverlayClient::DoProbe, this);
}

void OverlayClient::DoSendData() {
    uint64_t nowNs = Simulator::Now().GetNanoSeconds();

    Ptr<Packet> packet = Create<Packet>(GAME_PAYLOAD);
    packet->AddHeader(ProbeHeader::MakeData(m_dataSeq, nowNs, m_activePath));
    m_socket->SendTo(packet, 0,
        InetSocketAddress(m_paths[m_activePath].dstAddr,
                          m_paths[m_activePath].dstPort));
    m_paths[m_activePath].dataSent++;
    m_dataSeq++; m_totalData++;

    if (m_stopSendingAtS > 0.0
        && Simulator::Now().GetSeconds() + m_dataInterval.GetSeconds()
           > m_stopSendingAtS)
        return;

    m_dataEvent = Simulator::Schedule(m_dataInterval,
                                      &OverlayClient::DoSendData, this);
}

void OverlayClient::HandleRead(Ptr<Socket> socket) {
    Ptr<Packet> packet; Address from;
    while ((packet = socket->RecvFrom(from))) {
        if (packet->GetSize() < HEADER_SIZE) continue;
        ProbeHeader header; packet->RemoveHeader(header);

        if (header.GetType() == PacketType::DATA_ACK) {
            HandleDataAck(header);
            continue;
        }

        if (header.GetType() != PacketType::PROBE_ACK) continue;

        uint32_t seq    = header.GetSequence();
        uint8_t  pathId = header.GetPathId();
        uint64_t sendTimeNs = header.GetSendTimeNs();

        if (pathId >= (uint8_t)m_paths.size()) continue;
        PathInfo& path = m_paths[pathId];

        auto it = path.inFlight.find(seq);
        if (it == path.inFlight.end()) continue;
        path.inFlight.erase(it);
        path.probesRecv++;
        path.lastProbeReceived = true;
        path.missedProbes = 0;

        uint64_t nowNs = Simulator::Now().GetNanoSeconds();
        double rttMs = (nowNs - sendTimeNs) / 1e6;

        if (!path.hasSample) {
            path.smoothedRoundTripMs = rttMs;
            path.smoothedJitterMs    = 0.0;
            path.previousRoundTripMs = rttMs;
            path.hasSample           = true;
        } else {
            double consecutiveDelta = std::abs(rttMs - path.previousRoundTripMs);
            path.smoothedJitterMs = JITTER_ALPHA * consecutiveDelta
                                + (1.0 - JITTER_ALPHA) * path.smoothedJitterMs;
            path.smoothedRoundTripMs = EWMA_ALPHA * rttMs
                                   + (1.0 - EWMA_ALPHA) * path.smoothedRoundTripMs;
            path.previousRoundTripMs = rttMs;
        }

        double tNow = Simulator::Now().GetSeconds();
        NS_LOG_INFO(std::fixed << std::setprecision(2)
            << "[t=" << tNow << "s] ACK " << path.name
            << "  rtt=" << rttMs
            << "  jitter=" << path.smoothedJitterMs
            << "  lossRate=" << path.lossRate);

        if (m_csvProbes)
            *m_csvProbes << std::fixed << std::setprecision(6) << tNow
                << "," << (int)pathId << "," << path.name
                << "," << seq
                << "," << std::setprecision(4) << rttMs
                << "," << path.smoothedRoundTripMs
                << "," << path.smoothedJitterMs << "," << path.lossRate << "\n";
    }
}

void OverlayClient::HandleDataAck(const ProbeHeader& header) {
    uint8_t pathId = header.GetPathId();

    if (pathId >= (uint8_t)m_paths.size()) return;

    PathInfo& path = m_paths[pathId];
    uint64_t nowNs = Simulator::Now().GetNanoSeconds();
    double rttMs = (nowNs - header.GetSendTimeNs()) / 1e6;
    double gapMs = (m_lastDataAckTimeNs > 0)
                 ? (nowNs - m_lastDataAckTimeNs) / 1e6 : 0.0;
    m_lastDataAckTimeNs = nowNs;

    if (!m_hasDataRttSample) {
        m_smoothedDataRttMs = rttMs; m_smoothedDataJitterMs = 0.0; m_hasDataRttSample = true;
    } else {
        double consecutiveDelta = std::abs(rttMs - m_previousDataRttMs);
        m_smoothedDataJitterMs = JITTER_ALPHA * consecutiveDelta
                     + (1.0 - JITTER_ALPHA) * m_smoothedDataJitterMs;
        m_smoothedDataRttMs   = EWMA_ALPHA * rttMs + (1.0 - EWMA_ALPHA) * m_smoothedDataRttMs;
    }
    m_previousDataRttMs = rttMs;

    path.dataRecv++;
    m_totalDataRecv++;

    if (m_csvData) {
        *m_csvData << std::fixed << std::setprecision(6)
            << Simulator::Now().GetSeconds()
            << "," << header.GetSequence() << "," << (int)pathId << "," << path.name
            << "," << std::setprecision(4) << rttMs
            << "," << gapMs
            << "," << m_smoothedDataRttMs << "," << m_smoothedDataJitterMs << "\n";
    }
}

ProbeRound OverlayClient::BuildProbeRound() const {
    ProbeRound round;
    for (const auto& path : m_paths)
        round.paths.push_back(path.ToSample());

    double best = 1e9;
    round.myopicBaseline = 0;
    for (uint8_t index = 0; index < (uint8_t)round.paths.size(); index++) {
        if (!round.paths[index].valid) continue;
        
        double cost = round.paths[index].roundTripMs
                    + m_gaCfg.jitterPenaltyMs * round.paths[index].jitterMs
                    + m_gaCfg.lossPenaltyMs    * round.paths[index].lossRate;

        if (cost < best) { best = cost; round.myopicBaseline = index; }
    }
    return round;
}

void OverlayClient::SelectBestPath() {
    std::vector<ProbeSample> samples;
    for (const auto& path : m_paths) samples.push_back(path.ToSample());

    uint8_t newPath;
    switch (m_policy) {
        case Policy::DIRECT:   newPath = 0; break;
        case Policy::STATIC: newPath = m_fixedPath; break;
        case Policy::GREEDY:   newPath = m_ga.GreedySelect(samples); break;
        case Policy::GREEDY_H:
            newPath = m_ga.GreedySelect(samples, (int)m_activePath,
                                        m_greedyHysteresisMs);
            break;
        default:                 newPath = m_ga.Select(samples, (int)m_activePath);
    }

    if (newPath != m_activePath) {
        double switchTime = Simulator::Now().GetSeconds();

        auto decisionCost = [this](const PathInfo& path) {
            return path.smoothedRoundTripMs
                 + m_gaCfg.jitterPenaltyMs * path.smoothedJitterMs
                 + m_gaCfg.lossPenaltyMs    * path.lossRate;
        };
        double costFrom = decisionCost(m_paths[m_activePath]);
        double costTo   = decisionCost(m_paths[newPath]);

        std::cout << std::fixed << std::setprecision(2)
            << "  [t=" << switchTime << "s] *** TROCA: "
            << m_paths[m_activePath].name
            << " (custo=" << costFrom
            << "ms rtt=" << m_paths[m_activePath].smoothedRoundTripMs
            << " jitter=" << m_paths[m_activePath].smoothedJitterMs
            << " loss=" << m_paths[m_activePath].lossRate << ")"
            << "  ->  " << m_paths[newPath].name
            << " (custo=" << costTo
            << "ms rtt=" << m_paths[newPath].smoothedRoundTripMs
            << " jitter=" << m_paths[newPath].smoothedJitterMs
            << " loss=" << m_paths[newPath].lossRate << ")"
            << "  |  fitness=" << m_ga.Best().fitness
            << "  w=" << m_ga.Best().ToString() << "\n";

        if (m_csvSwitches)
            *m_csvSwitches << std::fixed << std::setprecision(6) << switchTime
                << "," << m_paths[m_activePath].name
                << "," << m_paths[newPath].name
                << "," << std::setprecision(4) << costFrom
                << "," << costTo << "\n";

        m_activePath = newPath;
        m_switchCount++;
        m_accumulatedCostGa += m_gaCfg.switchPenaltyMs;   // AG tambem paga a troca
    }
}

void OverlayClient::PrintFinalStats() const {
    double agreedPct = m_gaSelectCalls > 0
        ? 100.0 * m_gaAgreeGreedy / m_gaSelectCalls : 0.0;
    double baselinePct = m_gaSelectCalls > 0
        ? 100.0 * m_gaAgreeBaseline / m_gaSelectCalls : 0.0;

    std::cout << "\n==================================================\n"
              <<   "     ExitLag sobre BRITE -- AG Path Selection     \n"
              <<   "==================================================\n";

    for (const auto& path : m_paths) {
        double probeLoss = path.probesSent > 0
            ? 100.0 * (path.probesSent - path.probesRecv) / path.probesSent : 0.0;
        std::cout << "  [" << path.name << "]\n"
                  << "    Probes: " << path.probesSent << " env / "
                  << path.probesRecv << " recv (perda "
                  << std::fixed << std::setprecision(1) << probeLoss << "%)\n"
                  << "    SRTT=" << std::setprecision(2)
                  << path.smoothedRoundTripMs
                  << "ms  jitter=" << path.smoothedJitterMs << "ms\n"
                  << "    lossRate(EWMA)=" << path.lossRate << "\n"
                  << "    Dados:  " << path.dataSent << " env / "
                  << path.dataRecv << " devolvidos (perda "
                  << std::setprecision(1)
                  << (path.dataSent > 0
                       ? 100.0 * (path.dataSent - path.dataRecv) / path.dataSent
                       : 0.0)
                  << "%)\n\n";
    }

    const auto& best = m_ga.Best();
    std::cout << "  AG -- melhor individuo (geracao " << best.generation << "):\n"
              << "    w_rtt=" << std::fixed << std::setprecision(4) << best.weights[0]
              << "  w_jitter=" << best.weights[1]
              << "  w_loss=" << best.weights[2] << "\n"
              << "    histerese=" << best.hyst
              << "  fitness=" << best.fitness
              << "  (= -custo da janela, em ms eq.; maior = melhor)\n"
              << "  AG concordou com greedy: " << m_gaAgreeGreedy << "/"
              << m_gaSelectCalls << " (" << std::setprecision(1)
              << agreedPct << "%)\n"
              << "  Tempo no caminho do baseline miope: "
              << m_gaAgreeBaseline << "/"
              << m_gaSelectCalls << " (" << std::setprecision(1)
              << baselinePct << "%)\n\n";

    double improvementMs = (m_accumulatedCostGreedy > 0)
        ? 100.0 * (m_accumulatedCostGreedy - m_accumulatedCostGa) / m_accumulatedCostGreedy : 0.0;
    std::cout << std::setprecision(1)
              << "  --- POLITICA ATIVA vs GREEDY (custo acumulado, ms eq.) ---\n"
              << "    Ativa  : custo=" << m_accumulatedCostGa
              << "  trocas=" << m_switchCount << "\n"
              << "    Greedy : custo=" << m_accumulatedCostGreedy
              << "  trocas=" << m_greedySwitchCount << "\n"
              << "    Ganho da politica ativa: " << std::showpos << improvementMs << "%"
              << std::noshowpos
              << (improvementMs > 0.5 ? "   <-- SUPERA o greedy"
                              : (improvementMs < -0.5 ? "   <-- PERDE para o greedy"
                                              : "   <-- empate tecnico")) << "\n"
              << "    (penalidade por troca = " << m_gaCfg.switchPenaltyMs
              << " ms; com 0 o empate e o melhor resultado possivel)\n";

    double cpuMeanUs = 0.0, cpuP95 = 0.0, cpuMax = 0.0;
    if (!m_cpuAg.empty()) {
        std::vector<double> values = m_cpuAg;
        for (double sample : values) cpuMeanUs += sample;
        cpuMeanUs /= values.size();
        std::sort(values.begin(), values.end());
        cpuP95 = values[std::min(values.size() - 1,
                            (size_t)std::floor(0.95 * values.size()))];
        cpuMax = values.back();
        std::cout << std::setprecision(1)
                  << "  --- CUSTO DE CPU DO AG (us por rodada, "
                  << values.size() << " rodadas) ---\n"
                  << "    media=" << cpuMeanUs << "  p95=" << cpuP95
                  << "  max=" << cpuMax
                  << "   (intervalo de sondagem = 500000 us)\n";
    }
    std::cout << "==================================================\n\n";

    {
        std::ofstream summaryFile("summary.csv");
        summaryFile << "policy,data_sent,data_received,switches,"
             "probes_sent,probes_received,"
             "cpu_ga_mean_us,cpu_ga_p95_us,cpu_ga_max_us\n";
        uint32_t probesSentByClient = 0, probesReceivedByServer = 0;
        for (const auto& path : m_paths) {
            probesSentByClient += path.probesSent;
            probesReceivedByServer += path.probesRecv;
        }
        summaryFile << PolicyToText(m_policy) << ","
          << m_totalData << "," << m_totalDataRecv << ","
          << m_switchCount << ","
          << probesSentByClient << "," << probesReceivedByServer << ","
          << std::fixed << std::setprecision(1)
          << cpuMeanUs << "," << cpuP95 << "," << cpuMax << "\n";
    }
}

NS_OBJECT_ENSURE_REGISTERED(OverlayClient);
TypeId OverlayClient::GetTypeId() {
    static TypeId tid = TypeId("OverlayClient")
        .SetParent<Application>().AddConstructor<OverlayClient>();
    return tid;
}

struct LinkProfile { std::string rate; std::string delayTerm; };

static const LinkProfile HOME_LAN = {"1Gbps",   "0.3ms"};
static const LinkProfile LAST_MILE  = {"300Mbps", "5ms"};
static const LinkProfile BACKHAUL_ISP  = {"10Gbps",  "1ms"};
static const LinkProfile DATACENTER_EDGE      = {"10Gbps",  "0.5ms"};
static const LinkProfile INTRA_RACK    = {"10Gbps",  "0.1ms"};

static PointToPointHelper Link(const LinkProfile& profile) {
    PointToPointHelper helper;
    helper.SetDeviceAttribute("DataRate", StringValue(profile.rate));
    helper.SetChannelAttribute("Delay",   StringValue(profile.delayTerm));
    return helper;
}

static NetDeviceContainer
AttachLeafNode(Ptr<Node> host, Ptr<Node> coreRouter,
           const LinkProfile& profile, Ipv4AddressHelper& ipv4,
           Ipv4InterfaceContainer& assignedInterfaces) {
    NetDeviceContainer device = Link(profile).Install(host, coreRouter);
    assignedInterfaces = ipv4.Assign(device);
    ipv4.NewNetwork();
    return device;
}

static void
ExportCoreTopology(BriteTopologyHelper& brite, const std::string& outputPath)
{
    std::map<uint32_t, uint32_t> asOfNode;      // id ns-3 -> AS
    std::vector<uint32_t> rankingPosition;            // ids na ordem (AS, idx)
    bool sortedNodeIds = true;
    for (uint32_t sinkApps = 0; sinkApps < brite.GetNAs(); sinkApps++) {
        uint32_t lastHop = 0;
        for (uint32_t index = 0; index < brite.GetNNodesForAs(sinkApps); index++) {
            uint32_t id = brite.GetNodeForAs(sinkApps, index)->GetId();
            
            if (index > 0 && id <= lastHop) sortedNodeIds = false;

            lastHop = id;
            asOfNode[id] = sinkApps;
            rankingPosition.push_back(id);
        }
    }

    struct CoreEdge { uint32_t firstNodeId, secondNodeId; double delayMs, bandwidthMbps; };
    std::vector<CoreEdge> edges;
    std::map<uint32_t, uint32_t> nodeDegree;
    for (uint32_t id : rankingPosition) {
        Ptr<Node> node = NodeList::GetNode(id);
        for (uint32_t deviceIndex = 0; deviceIndex < node->GetNDevices(); deviceIndex++) {
            Ptr<PointToPointNetDevice> device =
                DynamicCast<PointToPointNetDevice>(node->GetDevice(deviceIndex));
            if (!device) continue;                                  // loopback
            Ptr<PointToPointChannel> channel =
                DynamicCast<PointToPointChannel>(device->GetChannel());
            if (!channel) continue;
            for (std::size_t peerIndex = 0; peerIndex < channel->GetNDevices(); peerIndex++) {
                uint32_t peerId = channel->GetDevice(peerIndex)->GetNode()->GetId();
                if (peerId == id || !asOfNode.count(peerId)) continue;   // nucleo
                
                nodeDegree[id]++;
                
                if (peerId < id) continue;                         // 1x por enlace
                TimeValue delayAttribute;
                channel->GetAttribute("Delay", delayAttribute);
                DataRateValue rateAttribute;
                device->GetAttribute("DataRate", rateAttribute);
                edges.push_back({id, peerId, delayAttribute.Get().GetSeconds() * 1e3,
                                   rateAttribute.Get().GetBitRate() / 1e6});
            }
        }
    }

    std::ofstream file(outputPath);
    if (!file) {
        std::cout << "[exportarNucleo] ERRO: nao foi possivel abrir " << outputPath << "\n";
        return;
    }
    file << "Topology: ( " << rankingPosition.size() << " Nodes, " << edges.size()
        << " Edges )\n"
        << "Model: exportado do ns-3 (BriteTopologyHelper, AssignStreams(3), run 1)\n\n"
        << "Nodes: ( " << rankingPosition.size() << " )\n";
    for (uint32_t id : rankingPosition)
        file << id << " 0 0 " << nodeDegree[id] << " " << nodeDegree[id] << " "
            << asOfNode[id] << " RT_NODE\n";
    
    file << "\nEdges: ( " << edges.size() << " )\n";
    
    for (std::size_t edgeIndex = 0; edgeIndex < edges.size(); edgeIndex++) {
        const CoreEdge& edge = edges[edgeIndex];
        file << edgeIndex << " " << edge.firstNodeId << " " << edge.secondNodeId << " 0 " << edge.delayMs << " "
            << edge.bandwidthMbps << " " << asOfNode[edge.firstNodeId] << " " << asOfNode[edge.secondNodeId]
            << " E_RT U\n";
    }

    std::cout << "[exportarNucleo] " << rankingPosition.size() << " nos, "
              << edges.size() << " enlaces -> " << outputPath << "\n";
    if (!sortedNodeIds)
        std::cout << "[exportarNucleo] AVISO: ids nao crescem com o idx dentro\n"
                  << "  de algum AS; o mapeamento id -> (AS, idx) do\n"
                  << "  mapeia_indices.py nao e confiavel neste arquivo. Use os\n"
                  << "  ids das ancoras impressos abaixo.\n";
}

static std::vector<Ptr<Node>>
DiscoverShortestPath(Ptr<Node> source, Ptr<Node> destination) {
    std::map<uint32_t, Ptr<Node>> predecessor;
    std::set<uint32_t> visited;
    std::queue<Ptr<Node>> frontier;

    frontier.push(source);
    visited.insert(source->GetId());

    while (!frontier.empty()) {
        Ptr<Node> currentNode = frontier.front(); frontier.pop();
        if (currentNode == destination) break;

        for (uint32_t index = 0; index < currentNode->GetNDevices(); index++) {
            Ptr<NetDevice> device = currentNode->GetDevice(index);
            Ptr<Channel> channel = device->GetChannel();
            
            if (!channel) continue;                       // loopback
            
            for (std::size_t innerIndex = 0; innerIndex < channel->GetNDevices(); innerIndex++) {
                Ptr<Node> neighbor = channel->GetDevice(innerIndex)->GetNode();
                if (neighbor == currentNode) continue;
                if (visited.count(neighbor->GetId())) continue;
                visited.insert(neighbor->GetId());
                predecessor[neighbor->GetId()] = currentNode;
                frontier.push(neighbor);
            }
        }
    }

    std::vector<Ptr<Node>> pathNodes;
    if (!visited.count(destination->GetId())) return pathNodes;  // sem caminho

    for (Ptr<Node> node = destination; node != nullptr; ) {
        pathNodes.push_back(node);
        if (node == source) break;
        auto it = predecessor.find(node->GetId());
        node = (it == predecessor.end()) ? nullptr : it->second;
    }
    std::reverse(pathNodes.begin(), pathNodes.end());
    return pathNodes;
}

static std::set<std::pair<uint32_t,uint32_t>>
LinksAlongPath(const std::vector<Ptr<Node>>& pathNodes) {
    std::set<std::pair<uint32_t,uint32_t>> links;
    for (std::size_t index = 0; index + 1 < pathNodes.size(); index++) {
        uint32_t firstNodeId = pathNodes[index]->GetId(), secondNodeId = pathNodes[index+1]->GetId();
        links.insert({std::min(firstNodeId,secondNodeId), std::max(firstNodeId,secondNodeId)});
    }
    return links;
}

static std::set<std::pair<uint32_t,uint32_t>>
OverlayPathLinks(Ptr<Node> clientNode, Ptr<Node> pop, Ptr<Node> serverNode) {
    auto forwardLinks   = LinksAlongPath(DiscoverShortestPath(clientNode, pop));
    auto returnLeg = LinksAlongPath(DiscoverShortestPath(pop, serverNode));
    forwardLinks.insert(returnLeg.begin(), returnLeg.end());
    return forwardLinks;
}

static std::size_t
ReportPathDisjointness(const std::string& name,
                   const std::set<std::pair<uint32_t,uint32_t>>& overlay,
                   const std::set<std::pair<uint32_t,uint32_t>>& directLinks,
                   const std::set<std::pair<uint32_t,uint32_t>>& accessOnly) {
    std::vector<std::pair<uint32_t,uint32_t>> sharedLinks;
    for (const auto& link : overlay)
        if (directLinks.count(link) && !accessOnly.count(link)) sharedLinks.push_back(link);

    std::cout << "  " << name << ": " << overlay.size() << " enlaces, "
              << sharedLinks.size() << " compartilhados com o caminho direto";
    if (sharedLinks.empty()) {
        std::cout << "  [OK - disjunto]\n";
    } else {
        std::cout << "  [ATENCAO - NAO disjunto]\n    enlaces comuns:";
        for (std::size_t index = 0; index < sharedLinks.size() && index < 8; index++)
            std::cout << " " << sharedLinks[index].first << "-" << sharedLinks[index].second;
        if (sharedLinks.size() > 8) std::cout << " ...";
        std::cout << "\n";
    }
    return sharedLinks.size();
}

static NetDeviceContainer
LinkBetween(Ptr<Node> nodeA, Ptr<Node> nodeB) {
    for (uint32_t index = 0; index < nodeA->GetNDevices(); index++) {
        Ptr<NetDevice> deviceA = nodeA->GetDevice(index);
        Ptr<Channel> channel = deviceA->GetChannel();
        if (!channel) continue;
        for (std::size_t innerIndex = 0; innerIndex < channel->GetNDevices(); innerIndex++) {
            Ptr<NetDevice> deviceB = channel->GetDevice(innerIndex);
            if (deviceB->GetNode() == nodeB) {
                NetDeviceContainer container;
                container.Add(deviceA); container.Add(deviceB);
                return container;
            }
        }
    }
    return NetDeviceContainer();
}

static NetDeviceContainer g_linkDirect;   // enlace do nucleo no caminho direto
static NetDeviceContainer g_pop1Ingress;    // nucleo <-> PoP1
static NetDeviceContainer g_linkPop1;     // enlace congestionado do PoP1
static NetDeviceContainer g_linkPop2;     // enlace congestionado do PoP2
static NetDeviceContainer g_pop2Ingress;    // nucleo <-> PoP2
static Time g_baseDelayDirect = MilliSeconds(0);
static Time g_baseDelayPop1   = MilliSeconds(0);
static Time g_baseDelayPop2   = MilliSeconds(0);

static void ApplyLinkLoss(NetDeviceContainer& devices, double lossRate,
                          const char* target,
                          int forwardTraversals, int returnTraversals) {
    double perDirectionRate = std::min(std::max(lossRate, 0.0), 1.0);
    if (devices.GetN() == 0) return;
    Ptr<RateErrorModel> errorModel = CreateObject<RateErrorModel>();
    errorModel->SetAttribute("ErrorRate", DoubleValue(perDirectionRate));
    errorModel->SetAttribute("ErrorUnit", StringValue("ERROR_UNIT_PACKET"));
    devices.Get(1)->SetAttribute("ReceiveErrorModel", PointerValue(errorModel));

    const int traversals = forwardTraversals + returnTraversals;
    double forwardLossProbability      = 1.0 - std::pow(1.0 - perDirectionRate, forwardTraversals);
    double roundTripLossProbability = 1.0 - std::pow(1.0 - perDirectionRate, forwardTraversals + returnTraversals);

    std::cout << "  [t=" << std::fixed << std::setprecision(1)
              << Simulator::Now().GetSeconds() << "s] >>> " << target
              << " -- " << std::setprecision(2) << (perDirectionRate * 100)
              << "%/travessia, " << traversals << " travessia"
              << (traversals > 1 ? "s" : "") << "/sentido "
              << (traversals > 1 ? "(folha de relay)" : "(enlace de transito)") << "\n"
              << "            -> perda sofrida: dados " << (forwardLossProbability * 100)
              << "% (ida)   probe " << (roundTripLossProbability * 100) << "% (ida-volta)\n"
              << std::setprecision(1);
}

static void ApplyLinkDelay(NetDeviceContainer& devices, Time base, double extraMs,
                         const char* target) {
    if (devices.GetN() == 0) return;
    Ptr<Channel> channel = devices.Get(0)->GetChannel();
    Time updated = base + MilliSeconds(extraMs);
    channel->SetAttribute("Delay", TimeValue(updated));
    std::cout << "  [t=" << std::fixed << std::setprecision(1)
              << Simulator::Now().GetSeconds() << "s] >>> " << target
              << " -- atraso " << base.GetMilliSeconds() << "ms -> "
              << updated.GetMilliSeconds() << "ms\n";
}

/* =============================================================================
 * MAIN
 * ========================================================================== */

using LinkSet = std::set<std::pair<uint32_t,uint32_t>>;

static bool
FindExclusiveLink(const std::vector<Ptr<Node>>& pathNodes,
                    const std::vector<const LinkSet*>& linkSetsToAvoid,
                    const std::set<uint32_t>& forbiddenNodes,
                    LinkSet& alreadyUsed,
                    Ptr<Node>& outA, Ptr<Node>& outB)
{
    if (pathNodes.size() < 6) return false;

    Ptr<Node> bestNodeA = nullptr, bestNodeB = nullptr;
    std::size_t middleIndex = pathNodes.size() / 2, bestDistanceToMiddle = pathNodes.size();

    for (std::size_t index = 2; index + 3 < pathNodes.size(); index++) {
        uint32_t firstNodeId = pathNodes[index]->GetId(), secondNodeId = pathNodes[index+1]->GetId();
        std::pair<uint32_t,uint32_t> linkPair{std::min(firstNodeId,secondNodeId), std::max(firstNodeId,secondNodeId)};
        bool forbidden = alreadyUsed.count(linkPair) > 0;

        if (forbiddenNodes.count(firstNodeId) || forbiddenNodes.count(secondNodeId)) forbidden = true;

        for (const auto* linkSet : linkSetsToAvoid)
            if (linkSet && linkSet->count(linkPair)) { forbidden = true; break; }

        if (forbidden) continue;

        std::size_t distanceToMiddle = (index > middleIndex) ? (index - middleIndex) : (middleIndex - index);
        if (distanceToMiddle < bestDistanceToMiddle) { bestDistanceToMiddle = distanceToMiddle; bestNodeA = pathNodes[index];
                                 bestNodeB = pathNodes[index+1]; }
    }

    if (!bestNodeA) return false;

    uint32_t firstNodeId = bestNodeA->GetId(), secondNodeId = bestNodeB->GetId();
    alreadyUsed.insert({std::min(firstNodeId,secondNodeId), std::max(firstNodeId,secondNodeId)});
    outA = bestNodeA; outB = bestNodeB;
    return true;
}

static void
DisableNode(Ptr<Node> node, std::string label)
{
    if (!node) {
        std::cout << "  [ERRO] falha: no nulo para o alvo '" << label << "'\n";
        return;
    }
    Ptr<Ipv4> ipv4 = node->GetObject<Ipv4>();
    
    if (!ipv4) return;

    /* comeca em 1: a interface 0 e o loopback */
    uint32_t changed = 0;
    for (uint32_t index = 1; index < ipv4->GetNInterfaces(); index++)
        if (ipv4->IsUp(index)) { ipv4->SetDown(index); changed++; }

    std::cout << "  [t=" << std::fixed << std::setprecision(2)
              << Simulator::Now().GetSeconds() << "s] >>> FALHA: no "
              << node->GetId() << " (" << label << ") -- "
              << changed << " interfaces derrubadas\n";
}

static void RestoreNode(Ptr<Node> node, std::string label) {
    if (!node) return;

    Ptr<Ipv4> ipv4 = node->GetObject<Ipv4>();
    
    if (!ipv4) return;
    uint32_t changed = 0;
    
    for (uint32_t index = 1; index < ipv4->GetNInterfaces(); index++)
        if (!ipv4->IsUp(index)) { ipv4->SetUp(index); changed++; }
    std::cout << "  [t=" << Simulator::Now().GetSeconds() << "s] >>> RESTAURADO: no "
              << node->GetId() << " (" << label << ") -- " << changed << " interfaces religadas\n";
}

static void
ReconvergeRouting()
{
    for (auto it = NodeList::Begin(); it != NodeList::End(); ++it) {
        Ptr<Ipv4> ipv4 = (*it)->GetObject<Ipv4>();
        if (!ipv4) continue;
        Ptr<Ipv4RoutingProtocol> routingProtocol = ipv4->GetRoutingProtocol();
        Ptr<Ipv4NixVectorRouting> nixRouting = DynamicCast<Ipv4NixVectorRouting>(routingProtocol);

        if (!nixRouting) {
            Ptr<Ipv4ListRouting> listRouting = DynamicCast<Ipv4ListRouting>(routingProtocol);
            if (listRouting)
                for (uint32_t index = 0; index < listRouting->GetNRoutingProtocols(); index++) {
                    int16_t prio;
                    nixRouting = DynamicCast<Ipv4NixVectorRouting>(
                              listRouting->GetRoutingProtocol(index, prio));
                    if (nixRouting) break;
                }
        }

        if (nixRouting) {
            nixRouting->FlushGlobalNixRoutingCache();
            std::cout << "  [t=" << std::fixed << std::setprecision(2)
                      << Simulator::Now().GetSeconds()
                      << "s] >>> ROTEAMENTO reconvergiu "
                         "(cache do Nix invalidado)\n";
            return;
        }
    }

    std::cout << "  [AVISO] protocolo Nix nao encontrado em no algum; o cache"
                 " NAO foi invalidado.\n"
                 "          A falha permanece como buraco negro -- os"
                 " resultados nao medem reconvergencia.\n";
}

struct BackgroundTrafficConfig {
    double   rateFraction;      // fracao da capacidade a injetar
    double   maxMbps;     // teto (reduz a capacidade do enlace se exceder)
    uint32_t queuePackets;        // tamanho da FIFO, em pacotes
    bool     tcp;
    double   onMean;      // duracao media das rajadas (s)
    double   offMean;     // duracao media das pausas (s)
    double   startS, stopS; // janela de atividade (s)
    uint16_t port;
    std::string capacityOverride;
};

static void
InstallBackgroundTraffic(NetDeviceContainer& devices, Ptr<Node> sourceNode, Ptr<Node> sinkNode,
             const BackgroundTrafficConfig& config, double simTime, const std::string& label)
{
    if (devices.GetN() < 2) return;

    TrafficControlHelper fifoTrafficControl;
    fifoTrafficControl.SetRootQueueDisc("ns3::FifoQueueDisc", "MaxSize",
        StringValue(std::to_string(config.queuePackets) + "p"));
    fifoTrafficControl.Uninstall(devices.Get(0));
    fifoTrafficControl.Install(devices.Get(0));

    if (!config.capacityOverride.empty()) {
        for (uint32_t index = 0; index < devices.GetN(); index++)
            devices.Get(index)->SetAttribute("DataRate",
                                        DataRateValue(DataRate(config.capacityOverride)));
    }

    DataRateValue installedRateAttribute;
    devices.Get(0)->GetAttribute("DataRate", installedRateAttribute);
    uint64_t baseRateBps = installedRateAttribute.Get().GetBitRate();
    uint64_t backgroundRateBps = (uint64_t)(baseRateBps * config.rateFraction);
    uint64_t capacityCeilingBps = (uint64_t)(config.maxMbps * 1e6);
    if (backgroundRateBps > capacityCeilingBps) {
        uint64_t raisedCapacityBps = (uint64_t)(capacityCeilingBps / config.rateFraction);
        for (uint32_t index = 0; index < devices.GetN(); index++)
            devices.Get(index)->SetAttribute("DataRate",
                                        DataRateValue(DataRate(raisedCapacityBps)));
        std::cout << "  [ajuste] " << label << ": enlace reduzido de "
                  << (baseRateBps / 1e6) << " para " << (raisedCapacityBps / 1e6)
                  << " Mbps (teto); declare na metodologia.\n";
        baseRateBps = raisedCapacityBps;
        backgroundRateBps = capacityCeilingBps;
    }

    Ptr<Ipv4> destinationIpv4 = sinkNode->GetObject<Ipv4>();
    int32_t destinationInterface = destinationIpv4->GetInterfaceForDevice(devices.Get(1));
    if (destinationInterface < 0) { std::cout << "  [ERRO] " << label
                             << ": interface nao encontrada\n"; return; }

    Ipv4Address destinationAddress = destinationIpv4->GetAddress(destinationInterface, 0).GetLocal();

    ApplicationContainer app;
    if (config.tcp) {
        BulkSendHelper trafficHelper("ns3::TcpSocketFactory",
                         InetSocketAddress(destinationAddress, config.port));
        trafficHelper.SetAttribute("MaxBytes", UintegerValue(0));
        trafficHelper.SetAttribute("SendSize", UintegerValue(1400));
        app = trafficHelper.Install(sourceNode);
    } else {
        OnOffHelper trafficHelper("ns3::UdpSocketFactory",
                      InetSocketAddress(destinationAddress, config.port));
        trafficHelper.SetAttribute("DataRate", DataRateValue(DataRate(backgroundRateBps)));
        trafficHelper.SetAttribute("PacketSize", UintegerValue(1400));
        trafficHelper.SetAttribute("OnTime", StringValue(
            "ns3::ExponentialRandomVariable[Mean=" + std::to_string(config.onMean) + "]"));
        trafficHelper.SetAttribute("OffTime", StringValue(
            "ns3::ExponentialRandomVariable[Mean=" + std::to_string(config.offMean) + "]"));
        app = trafficHelper.Install(sourceNode);
    }
    app.Start(Seconds(config.startS));
    app.Stop(Seconds(config.stopS));

    PacketSinkHelper sink(config.tcp ? "ns3::TcpSocketFactory" : "ns3::UdpSocketFactory",
                          InetSocketAddress(Ipv4Address::GetAny(), config.port));
    ApplicationContainer sinkApps = sink.Install(sinkNode);
    sinkApps.Start(Seconds(0));
    sinkApps.Stop(Seconds(simTime + 1));

    std::cout << "Fundo [" << label << "]: "
              << (config.tcp ? std::string("TCP BulkSend")
                        : std::to_string(backgroundRateBps / 1e6) + " Mbps UDP")
              << " em enlace de " << (baseRateBps / 1e6) << " Mbps, "
              << sourceNode->GetId() << "->" << sinkNode->GetId()
              << ", t=" << config.startS << "-" << config.stopS << "s"
              << ", on/off=" << config.onMean << "/" << config.offMean << "s"
              << ", FIFO " << config.queuePackets << "p\n";
}

int
main(int argc, char* argv[]) {
    std::string briteConf = "<caminho-para>/GUI_GEN.conf";
    uint32_t seed  = 1;
    double   simTime  = 80.0;
    bool     verbose  = false;
    bool     checkHops = true;

    double directDelayStartS    = 20.0;
    double directDelayEndS = 50.0;
    double directDelayExtraMs  = 80.0;
    double directLossStartS   = 20.0;
    double directLossEndS = 50.0;
    double directLossRate = 0.05;
    int    directLinkIndex  = -1;   // -1 = meio do caminho

    /* falha de no: ate tres eventos encadeados (cenario cascata) */
    double failureStartS = 0, failure2StartS = 0, failure3StartS = 0, convergenceS = 5.0;
    double failureEndS = 0.0;
    std::string failureTarget, failure2Target, failure3Target;

    /* Degradacao dos PoPs (opcional; 0 = nunca) */
    double pop1LossStartS = 0.0, pop1LossEndS = 0.0, pop1LossRate = 0.30;
    double pop2LossStartS = 0.0, pop2LossEndS = 0.0, pop2LossRate = 0.30;

    int gaPopSize = 20, gaGens = 15, gaHistory = 8;
    double gaSwitchPenalty = 15.0;   // ms equivalentes por troca de caminho
    double gaImmigrantFrac = 0.20;   // diversidade injetada por geracao
    double gaTailWeight     = 0.70;   // peso do p95 no objetivo (0=media, 1=p95)
    double gaLossPenaltyMs  = 300.0;  // ms equivalentes por unidade de perda
    /* Custo de cada ms de jitter, em ms equivalentes. O padrao 1 e neutro:
     * um ms de jitter custa um ms de atraso. Usado tanto pelo custo do AG
     * quanto pela politica gulosa, para que as duas sejam julgadas pela
     * mesma funcao objetivo. */
    double gaJitterPenaltyMs = 1.0;

    bool diagnosticsOnly = false;
    bool searchPopCandidates    = false;
    std::string exportCore = "";
    bool backgroundUsesTcp     = false;
    bool   backgroundEnabled   = true;
    double backgroundStartS  = 15.0;
    double backgroundStopS     = 70.0;
    double backgroundRateFraction  = 0.95;   // fracao da capacidade do enlace a injetar
    uint32_t fifoQueuePackets   = 100;    // pacotes na fila do enlace degradado
    double backgroundMaxMbps = 50.0;   // teto de taxa do trafego de fundo (ver 4b)
    std::string bottleneckCapacity = "10Mbps";
    std::string policyName    = "ga";
    uint32_t    fixedPath = 1;   // qual PoP usar em "static" (1=PoP1, 2=PoP2)
    double greedyHysteresisMs = 15.0;
    double drainTailS = 1.0;
    double directBaseLossRate = 0.0;
    double pop1BaseLossRate   = 0.0;
    double pop2BaseLossRate   = 0.0;
    double backgroundOnMean  = 0.8;    // duracao media das rajadas (s)
    double backgroundOffMean = 0.3;    // duracao media das pausas (s)
    double backgroundPop1RateFraction  = 1.05;
    double backgroundPop1StartS  = 5.0;
    double backgroundPop1StopS     = 78.0;
    double backgroundPop1OnMean  = 1.5;
    double backgroundPop1OffMean = 1.5;
    double backgroundPop2RateFraction  = 1.05;
    double backgroundPop2StartS  = 5.0;
    double backgroundPop2StopS     = 78.0;
    double backgroundPop2OnMean  = 1.5;
    double backgroundPop2OffMean = 1.5;

    CommandLine cmd(__FILE__);
    cmd.AddValue("briteConf", "arquivo de configuracao do BRITE", briteConf);
    cmd.AddValue("seed",   "semente do RNG (replicacoes)", seed);
    cmd.AddValue("simTime",   "duracao (s)", simTime);
    cmd.AddValue("verbose",   "logs detalhados", verbose);
    cmd.AddValue("checkHops", "ping de verificacao de hops", checkHops);
    cmd.AddValue("directDelayStartS",     "t degradacao de LATENCIA no caminho direto", directDelayStartS);
    cmd.AddValue("directDelayEndS", "t restauracao da latencia", directDelayEndS);
    cmd.AddValue("directDelayExtraMs",  "ms extras no enlace do caminho direto", directDelayExtraMs);
    cmd.AddValue("directLossStartS",     "t degradacao de PERDA no caminho direto", directLossStartS);
    cmd.AddValue("directLossEndS", "t restauracao da perda", directLossEndS);
    cmd.AddValue("directLossRate",   "fracao de perda no caminho direto", directLossRate);
    cmd.AddValue("directLinkIndex", "indice do enlace a degradar no caminho direto (-1=meio)", directLinkIndex);
    cmd.AddValue("failureStartS",       "instante da falha de no, em s (0 = sem falha)", failureStartS);
    cmd.AddValue("failureTarget",     "qual caminho derrubar: direct|pop1|pop2", failureTarget);
    cmd.AddValue("failure2StartS",      "instante da segunda falha (cenario cascata)", failure2StartS);
    cmd.AddValue("failure2Target",    "direto|pop1|pop2", failure2Target);
    cmd.AddValue("failure3StartS",      "instante da terceira falha (cenario cascata)", failure3StartS);
    cmd.AddValue("failure3Target",    "direto|pop1|pop2", failure3Target);
    cmd.AddValue("failureEndS", "Instante de restauracao total da falha (0=nunca)", failureEndS);
    cmd.AddValue("convergenceS", "atraso ate o roteamento reconvergir, em s "
                                  "(0 = nunca reconverge, vira buraco negro)", convergenceS);
    cmd.AddValue("pop1LossStartS",     "t degradacao de perda no PoP1 (0=nunca)", pop1LossStartS);
    cmd.AddValue("pop1LossEndS", "t restauracao PoP1", pop1LossEndS);
    cmd.AddValue("pop1LossRate",   "fracao de perda PoP1", pop1LossRate);
    cmd.AddValue("pop2LossStartS",     "t degradacao de perda no PoP2 (0=nunca)", pop2LossStartS);
    cmd.AddValue("pop2LossEndS", "t restauracao PoP2", pop2LossEndS);
    cmd.AddValue("pop2LossRate",   "fracao de perda PoP2", pop2LossRate);
    cmd.AddValue("gaPopSize", "tamanho da populacao do AG", gaPopSize);
    cmd.AddValue("gaGens",    "geracoes por round", gaGens);
    cmd.AddValue("gaHistory", "janela de historico", gaHistory);
    cmd.AddValue("gaTailWeight", "peso do p95 no objetivo do AG (0-1)", gaTailWeight);
    cmd.AddValue("gaLossPenalty","ms equivalentes por unidade de perda", gaLossPenaltyMs);
    cmd.AddValue("gaJitterPenalty","ms equivalentes por ms de jitter; usado pelo "
                 "AG e pela politica gulosa (1 = neutro)", gaJitterPenaltyMs);
    cmd.AddValue("gaImmigrantFrac", "fracao de individuos aleatorios por geracao",
                 gaImmigrantFrac);
    cmd.AddValue("gaSwitchPenalty", "custo (ms) de cada troca de caminho no fitness",
                 gaSwitchPenalty);
    cmd.AddValue("diagnosticsOnly", "verifica a topologia e sai, sem simular",
                 diagnosticsOnly);
    cmd.AddValue("searchPopCandidates", "ranqueia ancoras de PoP disjuntas do caminho direto",
                 searchPopCandidates);
    cmd.AddValue("exportCore",
                 "grava o nucleo BRITE simulado neste arquivo .brite e sai",
                 exportCore);
    cmd.AddValue("backgroundEnabled",  "tráfego de fundo no enlace do caminho direto",
                 backgroundEnabled);
    cmd.AddValue("backgroundStartS", "t inicio do trafego de fundo", backgroundStartS);
    cmd.AddValue("backgroundStopS",    "t fim do trafego de fundo", backgroundStopS);
    cmd.AddValue("backgroundRateFraction", "fracao da capacidade do enlace a saturar", backgroundRateFraction);
    cmd.AddValue("fifoQueuePackets",    "pacotes na fila FIFO do enlace degradado", fifoQueuePackets);
    cmd.AddValue("backgroundMaxMbps","teto de taxa do trafego de fundo (Mbps)", backgroundMaxMbps);
    cmd.AddValue("policy",    "politica do trafego: direto|estatico|greedy|greedy-h|ag", policyName);
    cmd.AddValue("fixedPath", "caminho usado pela politica estatica (1 ou 2)", fixedPath);
    cmd.AddValue("greedyHysteresisMs", "limiar (ms de custo) da politica greedy-h",
                 greedyHysteresisMs);
    cmd.AddValue("drainTailS", "margem (s) entre parar de enviar e fechar o "
                                "socket do cliente", drainTailS);
    cmd.AddValue("directBaseLossRate", "perda independente no caminho direto (0-1)", directBaseLossRate);
    cmd.AddValue("pop1BaseLossRate",   "perda independente no caminho do PoP1 (0-1)", pop1BaseLossRate);
    cmd.AddValue("pop2BaseLossRate",   "perda independente no caminho do PoP2 (0-1)", pop2BaseLossRate);
    cmd.AddValue("bottleneckCapacity",
                 "capacidade imposta aos 3 enlaces-gargalo (vazio = heterogeneo)",
                 bottleneckCapacity);
    cmd.AddValue("responsePayloadBytes", "bytes de carga na resposta do servidor "
                 "(50 = simetrico a ida; num jogo real o downstream e maior)",
                 g_responsePayloadBytes);
    cmd.AddValue("backgroundOnMean",  "duracao media das rajadas no caminho direto", backgroundOnMean);
    cmd.AddValue("backgroundOffMean", "duracao media das pausas no caminho direto", backgroundOffMean);
    cmd.AddValue("backgroundPop1RateFraction", "fracao da capacidade no enlace do PoP1 (0=sem carga)", backgroundPop1RateFraction);
    cmd.AddValue("backgroundPop1StartS", "t inicio do fundo no PoP1", backgroundPop1StartS);
    cmd.AddValue("backgroundPop1StopS",    "t fim do fundo no PoP1", backgroundPop1StopS);
    cmd.AddValue("backgroundPop1OnMean", "rajada media no PoP1 (s)", backgroundPop1OnMean);
    cmd.AddValue("backgroundPop1OffMean","pausa media no PoP1 (s)", backgroundPop1OffMean);
    cmd.AddValue("backgroundPop2RateFraction", "fracao da capacidade no enlace do PoP2 (0=sem carga)", backgroundPop2RateFraction);
    cmd.AddValue("backgroundPop2StartS", "t inicio do fundo no PoP2", backgroundPop2StartS);
    cmd.AddValue("backgroundPop2StopS",    "t fim do fundo no PoP2", backgroundPop2StopS);
    cmd.AddValue("backgroundPop2OnMean", "rajada media no PoP2 (s)", backgroundPop2OnMean);
    cmd.AddValue("backgroundPop2OffMean","pausa media no PoP2 (s)", backgroundPop2OffMean);
    cmd.AddValue("backgroundUsesTcp",    "usa TCP BulkSend no trafego de fundo (senao UDP)", backgroundUsesTcp);
    cmd.Parse(argc, argv);

    if (verbose) LogComponentEnable("ExitLagBrite", LOG_LEVEL_INFO);

    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1);

    BriteTopologyHelper brite(briteConf);
    brite.AssignStreams(3);

    InternetStackHelper internetStack;
    Ipv4NixVectorHelper nixRouting;
    internetStack.SetRoutingHelper(nixRouting);
    brite.BuildBriteTopology(internetStack);

    Ipv4AddressHelper coreIpHelper;
    coreIpHelper.SetBase("10.0.0.0", "255.255.255.252");
    brite.AssignIpv4Addresses(coreIpHelper);

    std::cout << "Nucleo BRITE: " << brite.GetNAs() << " ASes, "
              << brite.GetNNodesTopology() << " roteadores.\n";

    if (!exportCore.empty()) {
        ExportCoreTopology(brite, exportCore);
        std::cout << "  ancoras (id ns-3): cliente="
                  << brite.GetNodeForAs(AS_CLIENTE,  IDX_CLIENTE)->GetId()
                  << "  servidor="
                  << brite.GetNodeForAs(AS_SERVIDOR, IDX_SERVIDOR)->GetId()
                  << "  pop1="
                  << brite.GetNodeForAs(AS_POP1,     IDX_POP1)->GetId()
                  << "  pop2="
                  << brite.GetNodeForAs(AS_POP2,     IDX_POP2)->GetId()
                  << "\n[--exportCore] encerrando sem simular.\n";
        Simulator::Destroy();
        return 0;
    }

    RngSeedManager::SetRun(seed);

    Ptr<Node> clientAnchor  = brite.GetNodeForAs(AS_CLIENTE,  IDX_CLIENTE);
    Ptr<Node> serverAnchor = brite.GetNodeForAs(AS_SERVIDOR, IDX_SERVIDOR);
    Ptr<Node> pop1Anchor     = brite.GetNodeForAs(AS_POP1,     IDX_POP1);
    Ptr<Node> pop2Anchor     = brite.GetNodeForAs(AS_POP2,     IDX_POP2);

    /* ---------------------------------------------------------------------
     * 2. NOS PROPRIOS
     * ------------------------------------------------------------------- */
    Ptr<Node> clientNode      = CreateObject<Node>();
    Ptr<Node> homeRouter = CreateObject<Node>();
    Ptr<Node> ispAggregator     = CreateObject<Node>();
    Ptr<Node> serverNode     = CreateObject<Node>();
    Ptr<Node> datacenterTor        = CreateObject<Node>();
    Ptr<Node> pop1         = CreateObject<Node>();
    Ptr<Node> pop2         = CreateObject<Node>();

    NodeContainer ownNodes;
    ownNodes.Add(clientNode); ownNodes.Add(homeRouter); ownNodes.Add(ispAggregator);
    ownNodes.Add(serverNode); ownNodes.Add(datacenterTor);
    ownNodes.Add(pop1); ownNodes.Add(pop2);
    internetStack.Install(ownNodes);

    Ipv4AddressHelper accessIpHelper;
    accessIpHelper.SetBase("10.200.0.0", "255.255.255.252");

    NetDeviceContainer homeLanDevices = Link(HOME_LAN).Install(clientNode, homeRouter);
    NetDeviceContainer lastMileDevices;
    {
        PointToPointHelper helper = Link(LAST_MILE);
        helper.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", StringValue("1p"));
        lastMileDevices = helper.Install(homeRouter, ispAggregator);
    }
    NetDeviceContainer backhaulDevices = Link(BACKHAUL_ISP).Install(ispAggregator, clientAnchor);

    Ipv4InterfaceContainer homeLanInterfaces = accessIpHelper.Assign(homeLanDevices);  accessIpHelper.NewNetwork();
    accessIpHelper.Assign(lastMileDevices);     accessIpHelper.NewNetwork();
    accessIpHelper.Assign(backhaulDevices);  accessIpHelper.NewNetwork();
    Ipv4Address clientIpHelper = homeLanInterfaces.GetAddress(0);

    NetDeviceContainer dcEdgeDevices = Link(DATACENTER_EDGE).Install(serverAnchor, datacenterTor);
    NetDeviceContainer rackDevices    = Link(INTRA_RACK).Install(datacenterTor, serverNode);
    accessIpHelper.Assign(dcEdgeDevices); accessIpHelper.NewNetwork();
    Ipv4InterfaceContainer rackInterfaces = accessIpHelper.Assign(rackDevices); accessIpHelper.NewNetwork();
    Ipv4Address serverIpHelper = rackInterfaces.GetAddress(1);

    Ipv4InterfaceContainer pop1Interfaces, pop2Interfaces;
    g_pop1Ingress = AttachLeafNode(pop1, pop1Anchor, DATACENTER_EDGE, accessIpHelper, pop1Interfaces);
    g_pop2Ingress = AttachLeafNode(pop2, pop2Anchor, DATACENTER_EDGE, accessIpHelper, pop2Interfaces);
    Ipv4Address pop1IpHelper = pop1Interfaces.GetAddress(0);
    Ipv4Address pop2IpHelper = pop2Interfaces.GetAddress(0);
    g_baseDelayPop1 = MilliSeconds(0);
    g_baseDelayPop2 = MilliSeconds(0);

    std::cout << "Enderecos -> cliente=" << clientIpHelper
              << "  servidor=" << serverIpHelper
              << "  pop1=" << pop1IpHelper << "  pop2=" << pop2IpHelper << "\n";

    std::vector<Ptr<Node>> directPath = DiscoverShortestPath(clientNode, serverNode);
    std::cout << "\nCaminho direto descoberto: " << directPath.size()
              << " nos (" << (directPath.size() - 1) << " hops)\n";
    if (directPath.size() < 4) {
        std::cout << "  [ERRO] caminho curto demais -- verifique a anexacao.\n";
        return 1;
    }

    std::size_t linkIndex = (directLinkIndex >= 0)
        ? (std::size_t)directLinkIndex
        : directPath.size() / 2;
    if (linkIndex + 1 >= directPath.size()) linkIndex = directPath.size() - 2;
    if (linkIndex < 3) linkIndex = 3;   // pula a cadeia de acesso do cliente (3 hops)

    Ptr<Node> degradedNodeA = directPath[linkIndex], degradedNodeB = directPath[linkIndex + 1];
    g_linkDirect = LinkBetween(degradedNodeA, degradedNodeB);
    if (g_linkDirect.GetN() < 2) {
        std::cout << "  [ERRO] nao encontrei o enlace entre os nos "
                  << degradedNodeA->GetId() << " e " << degradedNodeB->GetId() << "\n";
        return 1;
    }
    {
        TimeValue delayAttribute;
        g_linkDirect.Get(0)->GetChannel()->GetAttribute("Delay", delayAttribute);
        g_baseDelayDirect = delayAttribute.Get();
    }
    std::cout << "  Enlace a degradar: nos " << degradedNodeA->GetId() << " <-> "
              << degradedNodeB->GetId() << " (indice " << linkIndex << " do caminho, atraso base "
              << g_baseDelayDirect.GetMilliSeconds() << "ms)\n";

    auto directPathLinks = LinksAlongPath(directPath);

    std::set<std::pair<uint32_t,uint32_t>> accessLinks;
    {
        auto add = [&](Ptr<Node> firstNode, Ptr<Node> secondNode) {
            accessLinks.insert({std::min(firstNode->GetId(), secondNode->GetId()),
                                  std::max(firstNode->GetId(), secondNode->GetId())});
        };
        add(clientNode, homeRouter); add(homeRouter, ispAggregator);
        add(ispAggregator, clientAnchor);
        add(serverAnchor, datacenterTor); add(datacenterTor, serverNode);
    }

    std::cout << "\n--- Verificacao de disjuncao dos caminhos de overlay ---\n";
    auto pop1Links = OverlayPathLinks(clientNode, pop1, serverNode);
    auto pop2Links = OverlayPathLinks(clientNode, pop2, serverNode);
    std::size_t sharedWithPop1 = ReportPathDisjointness("PoP1", pop1Links, directPathLinks, accessLinks);
    std::size_t sharedWithPop2 = ReportPathDisjointness("PoP2", pop2Links, directPathLinks, accessLinks);

    std::pair<uint32_t,uint32_t> degradedLink = {std::min(degradedNodeA->GetId(), degradedNodeB->GetId()),
                                           std::max(degradedNodeA->GetId(), degradedNodeB->GetId())};
    bool pop1SharesDegradedLink = pop1Links.count(degradedLink) > 0;
    bool pop2SharesDegradedLink = pop2Links.count(degradedLink) > 0;
    std::cout << "  Enlace degradado (" << degradedLink.first << "-" << degradedLink.second
              << ") esta no caminho do PoP1? " << (pop1SharesDegradedLink ? "SIM" : "nao")
              << " | PoP2? " << (pop2SharesDegradedLink ? "SIM" : "nao") << "\n";
    if (pop1SharesDegradedLink || pop2SharesDegradedLink) {
        std::cout << "  >>> AVISO: pelo menos um PoP sofrera a degradacao junto\n"
                  << "      com o caminho direto. O overlay nao tera como\n"
                  << "      contorna-la por ele. Troque a ancora desse PoP\n"
                  << "      (--rank do mapeia_indices.py) ou o enlace degradado\n"
                  << "      (--directLinkIndex).\n";
    }
    if (sharedWithPop1 && sharedWithPop2)
        std::cout << "  >>> AVISO: NENHUM PoP e disjunto do caminho direto.\n";
    std::cout << "\n  VERIFIQUE em probes.csv: o rtt_ms do Direct deve subir em t="
              << directDelayStartS << "s e o dos PoPs disjuntos NAO.\n"
              << "  Se o Direct nao subir, o Nix escolheu outra rota que a BFS\n"
              << "  -- tente outro --directLinkIndex.\n\n";

    Ptr<OutputStreamWrapper> routingStream =
        Create<OutputStreamWrapper>("routes.txt", std::ios::out);
    *routingStream->GetStream() << "degraded link: " << degradedNodeA->GetId()
                        << " <-> " << degradedNodeB->GetId() << "\n"
                        << "Procure os IPs desses nos nos caminhos abaixo.\n\n";
    nixRouting.PrintRoutingPathAt(Seconds(0.1), clientNode,
                                          serverIpHelper, routingStream);
    nixRouting.PrintRoutingPathAt(Seconds(0.1), clientNode,
                                          pop1IpHelper, routingStream);
    nixRouting.PrintRoutingPathAt(Seconds(0.1), clientNode,
                                          pop2IpHelper, routingStream);
    nixRouting.PrintRoutingPathAt(Seconds(0.1), pop1,
                                          serverIpHelper, routingStream);
    *routingStream->GetStream() << "\n===== RETURN PATHS =====\n\n";
    nixRouting.PrintRoutingPathAt(Seconds(0.1), serverNode, clientIpHelper, routingStream);
    nixRouting.PrintRoutingPathAt(Seconds(0.1), serverNode, pop1IpHelper,    routingStream);
    nixRouting.PrintRoutingPathAt(Seconds(0.1), serverNode, pop2IpHelper,    routingStream);
    nixRouting.PrintRoutingPathAt(Seconds(0.1), pop1,     clientIpHelper, routingStream);
    nixRouting.PrintRoutingPathAt(Seconds(0.1), pop2,     clientIpHelper, routingStream);
    nixRouting.PrintRoutingPathAt(Seconds(0.1), pop2,
                                          serverIpHelper, routingStream);
    std::cout << "  Rotas REAIS do Nix serao gravadas em routes.txt\n"
              << "  (a BFS acima e apenas uma aproximacao; em caso de\n"
              << "   divergencia, vale o arquivo).\n\n";

    if (diagnosticsOnly && !searchPopCandidates) {
        Simulator::Stop(Seconds(0.2));
        Simulator::Run();
        std::cout << "[--diagnosticsOnly] rotas reais em routes.txt; "
                  << "encerrando sem simular o cenario.\n";
        Simulator::Destroy();
        return 0;
    }

    if (searchPopCandidates) {
        std::cout << "--- Busca de ancoras de PoP disjuntas do caminho direto ---\n";

        struct PopCandidate { uint32_t nodeId; uint32_t sinkApps, idx; std::size_t sharedLinks;
                      std::size_t sharedWithPop1Core; std::size_t hopCount; bool usesDegradedLink; };
        std::vector<PopCandidate> candidates;
        auto pop1CoreLinks = LinksAlongPath(DiscoverShortestPath(clientAnchor, pop1Anchor));
        {
            auto coreLinks = LinksAlongPath(DiscoverShortestPath(pop1Anchor, serverAnchor));
            pop1CoreLinks.insert(coreLinks.begin(), coreLinks.end());
        }

        for (uint32_t sinkApps = 0; sinkApps < brite.GetNAs(); sinkApps++) {
            for (uint32_t index = 0; index < brite.GetNNodesForAs(sinkApps); index++) {
                Ptr<Node> candidate = brite.GetNodeForAs(sinkApps, index);
                if (candidate == clientAnchor || candidate == serverAnchor) continue;

                auto linksToCandidate = LinksAlongPath(DiscoverShortestPath(clientAnchor, candidate));
                auto linksFromCandidate = LinksAlongPath(DiscoverShortestPath(candidate, serverAnchor));
                std::size_t hopCount = linksToCandidate.size() + linksFromCandidate.size();
                linksToCandidate.insert(linksFromCandidate.begin(), linksFromCandidate.end());

                std::size_t sharedLinks = 0, sharedWithPop1Core = 0;
                for (const auto& link : linksToCandidate) {
                    if (accessLinks.count(link)) continue;
                    if (directPathLinks.count(link)) sharedLinks++;
                    if (pop1CoreLinks.count(link))   sharedWithPop1Core++;
                }

                candidates.push_back({candidate->GetId(), sinkApps, index, sharedLinks, sharedWithPop1Core, hopCount,
                                 linksToCandidate.count(degradedLink) > 0});
            }
        }

        std::sort(candidates.begin(), candidates.end(), [](const PopCandidate& first, const PopCandidate& second) {
            if (first.usesDegradedLink != second.usesDegradedLink) 
                return !first.usesDegradedLink;
            if (first.sharedLinks != second.sharedLinks) 
                return first.sharedLinks < second.sharedLinks;
            if (first.sharedWithPop1Core != second.sharedWithPop1Core) 
                return first.sharedWithPop1Core < second.sharedWithPop1Core;

            return first.hopCount < second.hopCount;
        });

        std::cout << "  Melhores candidatos (enlace degradado = " << degradedLink.first
                  << "-" << degradedLink.second << "; caminho direto tem "
                  << directPathLinks.size() << " enlaces):\n"
                  << "    AS  idx   no   comuns  c/PoP1  hops  degradado?\n";
        for (std::size_t rank = 0; rank < candidates.size() && rank < 12; rank++) {
            const PopCandidate& entry = candidates[rank];
            std::cout << "    " << std::setw(3) << entry.sinkApps
                      << " " << std::setw(4) << entry.idx
                      << " " << std::setw(5) << entry.nodeId
                      << " " << std::setw(7) << entry.sharedLinks
                      << " " << std::setw(7) << entry.sharedWithPop1Core
                      << " " << std::setw(5) << entry.hopCount
                      << "   " << (entry.usesDegradedLink ? "SIM" : "nao") << "\n";
        }
        std::cout << "\n  Edite topologia-indices.h com o AS/idx escolhido "
                  << "(AS_POP2 / IDX_POP2) e rode\n"
                  << "  novamente --diagnosticsOnly para confirmar.\n\n";

        if (diagnosticsOnly) {
            Simulator::Stop(Seconds(0.2)); Simulator::Run();
            Simulator::Destroy(); return 0;
        }
    }

    if (checkHops) {
        PingHelper pingHelper(serverIpHelper);
        pingHelper.SetAttribute("Count", UintegerValue(3));
        pingHelper.SetAttribute("Interval", TimeValue(Seconds(1.0)));
        ApplicationContainer appPing = pingHelper.Install(clientNode);
        appPing.Start(Seconds(0.2));
        appPing.Stop(Seconds(4.0));
    }

    const uint16_t BACKGROUND_PORT = 9999;

    LinkSet usedLinks;
    std::set<uint32_t> leafNodes = {
        clientNode->GetId(), homeRouter->GetId(), ispAggregator->GetId(),
        serverNode->GetId(), datacenterTor->GetId(),
        pop1->GetId(), pop2->GetId()
    };

    auto pathTo = [&](Ptr<Node> pop) {
        std::vector<Ptr<Node>> toPop = DiscoverShortestPath(clientNode, pop);
        std::vector<Ptr<Node>> fromPop = DiscoverShortestPath(pop, serverNode);
        if (!toPop.empty() && fromPop.size() > 1)
            toPop.insert(toPop.end(), fromPop.begin() + 1, fromPop.end());
        return toPop;
    };
    std::vector<Ptr<Node>> pop1Path = pathTo(pop1);
    std::vector<Ptr<Node>> pop2Path = pathTo(pop2);

    if (backgroundEnabled && backgroundRateFraction > 0) {
        usedLinks.insert(degradedLink);
        BackgroundTrafficConfig probesFile{backgroundRateFraction, backgroundMaxMbps, fifoQueuePackets, backgroundUsesTcp,
                      backgroundOnMean, backgroundOffMean, backgroundStartS, backgroundStopS,
                      BACKGROUND_PORT, bottleneckCapacity};
        InstallBackgroundTraffic(g_linkDirect, degradedNodeA, degradedNodeB, probesFile, simTime, "caminho direto");
    }

    Ptr<Node> pop1LinkNodeA = nullptr, pop1LinkNodeB = nullptr, pop2LinkNodeA = nullptr, pop2LinkNodeB = nullptr;
    if (FindExclusiveLink(pop1Path, {&directPathLinks, &pop2Links, &accessLinks},
                            leafNodes, usedLinks, pop1LinkNodeA, pop1LinkNodeB))
        g_linkPop1 = LinkBetween(pop1LinkNodeA, pop1LinkNodeB);
    else
        std::cout << "  [AVISO] sem enlace de transito exclusivo para o PoP1.\n";

    if (FindExclusiveLink(pop2Path, {&directPathLinks, &pop1Links, &accessLinks},
                            leafNodes, usedLinks, pop2LinkNodeA, pop2LinkNodeB))
        g_linkPop2 = LinkBetween(pop2LinkNodeA, pop2LinkNodeB);
    else
        std::cout << "  [AVISO] sem enlace de transito exclusivo para o PoP2.\n";

    if (backgroundEnabled && backgroundPop1RateFraction > 0 && g_linkPop1.GetN() >= 2) {
        BackgroundTrafficConfig probesFile{backgroundPop1RateFraction, backgroundMaxMbps, fifoQueuePackets, false,
                      backgroundPop1OnMean, backgroundPop1OffMean,
                      backgroundPop1StartS, backgroundPop1StopS,
                      (uint16_t)(BACKGROUND_PORT + 1), bottleneckCapacity};
        InstallBackgroundTraffic(g_linkPop1, pop1LinkNodeA, pop1LinkNodeB, probesFile, simTime, "caminho do PoP1");
    }
    if (backgroundEnabled && backgroundPop2RateFraction > 0 && g_linkPop2.GetN() >= 2) {
        BackgroundTrafficConfig probesFile{backgroundPop2RateFraction, backgroundMaxMbps, fifoQueuePackets, false,
                      backgroundPop2OnMean, backgroundPop2OffMean,
                      backgroundPop2StartS, backgroundPop2StopS,
                      (uint16_t)(BACKGROUND_PORT + 2), bottleneckCapacity};
        InstallBackgroundTraffic(g_linkPop2, pop2LinkNodeA, pop2LinkNodeB, probesFile, simTime, "caminho do PoP2");
    }

    if (directBaseLossRate > 0 && g_linkDirect.GetN() >= 2)
        ApplyLinkLoss(g_linkDirect, directBaseLossRate,
                      "caminho direto (perda base)", 1, 0);
        if (pop1BaseLossRate > 0 && g_linkPop1.GetN() >= 2)
            ApplyLinkLoss(g_linkPop1, pop1BaseLossRate, "caminho do PoP1 (perda base)", 2, 2);
        if (pop2BaseLossRate > 0 && g_linkPop2.GetN() >= 2)
            ApplyLinkLoss(g_linkPop2, pop2BaseLossRate, "caminho do PoP2 (perda base)", 2, 2);

    const uint16_t RELAY_PORT = 7000, SERVER_PORT = 8000;

    Ptr<OverlayServer> serverApp = CreateObject<OverlayServer>();
    serverApp->Setup(SERVER_PORT, "data.csv");
    serverNode->AddApplication(serverApp);
    serverApp->SetStartTime(Seconds(0));
    serverApp->SetStopTime(Seconds(simTime + 1));

    Ptr<OverlayRelay> relay1Node = CreateObject<OverlayRelay>();
    relay1Node->Setup("PoP1", RELAY_PORT, serverIpHelper, SERVER_PORT);
    pop1->AddApplication(relay1Node);
    relay1Node->SetStartTime(Seconds(0));
    relay1Node->SetStopTime(Seconds(simTime + 1));

    Ptr<OverlayRelay> relay2Node = CreateObject<OverlayRelay>();
    relay2Node->Setup("PoP2", RELAY_PORT, serverIpHelper, SERVER_PORT);
    pop2->AddApplication(relay2Node);
    relay2Node->SetStartTime(Seconds(0));
    relay2Node->SetStopTime(Seconds(simTime + 1));

    GaConfig gaCfg;
    gaCfg.popSize         = gaPopSize;
    gaCfg.generations     = gaGens;
    gaCfg.histWindow      = gaHistory;
    gaCfg.switchPenaltyMs = gaSwitchPenalty;
    gaCfg.rngSeed         = seed;   // AG varia junto com a replicacao
    gaCfg.immigrantFrac   = gaImmigrantFrac;
    gaCfg.tailWeight       = gaTailWeight;
    gaCfg.lossPenaltyMs    = gaLossPenaltyMs;
    gaCfg.jitterPenaltyMs = gaJitterPenaltyMs;

    Ptr<OverlayClient> clientApp = CreateObject<OverlayClient>();
    clientApp->AddPath("Direct", serverIpHelper, SERVER_PORT);
    clientApp->AddPath("PoP1",   pop1IpHelper,     RELAY_PORT);
    clientApp->AddPath("PoP2",   pop2IpHelper,     RELAY_PORT);
    clientApp->SetPolicy(PolicyFromText(policyName), (uint8_t)fixedPath);
    clientApp->SetGreedyHysteresis(greedyHysteresisMs);
    clientApp->SetStopSendingAt(simTime - drainTailS);
    clientApp->SetGaConfig(gaCfg);
    clientApp->SetProbeInterval(MilliSeconds(500));
    clientApp->SetDataInterval(MilliSeconds(50));   // ~20 pps (tick de jogo)
    clientApp->OpenCsvFiles("probes.csv", "switches.csv", "ga_evolution.csv",
                            "client_data.csv");
    clientNode->AddApplication(clientApp);
    clientApp->SetStartTime(Seconds(5));   // apos o ping de verificacao
    clientApp->SetStopTime(Seconds(simTime));

    if (directDelayStartS > 0 && directDelayStartS < simTime) {
        Simulator::Schedule(Seconds(directDelayStartS), &ApplyLinkDelay,
                            g_linkDirect, g_baseDelayDirect,
                            directDelayExtraMs, "CAMINHO DIRETO");
        if (directDelayEndS > directDelayStartS && directDelayEndS < simTime)
            Simulator::Schedule(Seconds(directDelayEndS), &ApplyLinkDelay,
                                g_linkDirect, g_baseDelayDirect,
                                0.0, "CAMINHO DIRETO (restaurado)");
    }
    if (directLossStartS > 0 && directLossStartS < simTime) {
        Simulator::Schedule(Seconds(directLossStartS), &ApplyLinkLoss,
                            g_linkDirect, directLossRate,
                            "CAMINHO DIRETO", 1, 0);
        if (directLossEndS > directLossStartS && directLossEndS < simTime)
            Simulator::Schedule(Seconds(directLossEndS), &ApplyLinkLoss,
                                g_linkDirect, directBaseLossRate,
                                "CAMINHO DIRETO (restaurado)", 1, 0);
    }
    if (pop1LossStartS > 0 && pop1LossStartS < simTime) {
        Simulator::Schedule(Seconds(pop1LossStartS), &ApplyLinkLoss,
                            g_pop1Ingress, pop1LossRate, "PoP1", 2, 2);
        if (pop1LossEndS > pop1LossStartS && pop1LossEndS < simTime)
            Simulator::Schedule(Seconds(pop1LossEndS), &ApplyLinkLoss,
                                g_pop1Ingress, 0.0, "PoP1 (restaurado)", 2, 2);
    }
    if (pop2LossStartS > 0 && pop2LossStartS < simTime) {
        Simulator::Schedule(Seconds(pop2LossStartS), &ApplyLinkLoss,
                            g_pop2Ingress, pop2LossRate, "PoP2", 2, 2);
        if (pop2LossEndS > pop2LossStartS && pop2LossEndS < simTime)
            Simulator::Schedule(Seconds(pop2LossEndS), &ApplyLinkLoss,
                                g_pop2Ingress, 0.0, "PoP2 (restaurado)", 2, 2);
    }

    {
        struct { double atSeconds; std::string target; } failureEvents[] = {
            { failureStartS,  failureTarget  },
            { failure2StartS, failure2Target },
            { failure3StartS, failure3Target },
        };
        for (const auto& event : failureEvents) {
            if (event.atSeconds <= 0 || event.atSeconds >= simTime || event.target.empty())
                continue;
            Ptr<Node> node = (event.target == "direct") ? degradedNodeB
                         : (event.target == "pop1")   ? pop1LinkNodeB
                         : (event.target == "pop2")   ? pop2LinkNodeB
                         : nullptr;
            if (!node) {
                NS_ABORT_MSG("--failureTarget desconhecido: '" << event.target
                             << "' (use direct|pop1|pop2)");
            }

            NetDeviceContainer& targetDevices = (event.target == "direct") ? g_linkDirect
                                       : (event.target == "pop1")   ? g_pop1Ingress
                                                               : g_pop2Ingress;
            Simulator::Schedule(Seconds(event.atSeconds), &ApplyLinkLoss,
                                targetDevices, 1.0, "FALHA (buraco negro)",
                                (event.target == "direct") ? 1 : 2,
                                (event.target == "direct") ? 0 : 2);

            std::cout << "  Falha programada: t=" << event.atSeconds << "s, alvo "
                      << event.target << " (no " << node->GetId() << ")";

            if (event.target == "direct" && convergenceS > 0
                && event.atSeconds + convergenceS < simTime) {
                Simulator::Schedule(Seconds(event.atSeconds + convergenceS),
                                    &DisableNode, node, event.target);
                Simulator::Schedule(Seconds(event.atSeconds + convergenceS),
                                    &ReconvergeRouting);
                std::cout << ", reconvergencia em t="
                          << (event.atSeconds + convergenceS) << "s";
            } else if (event.target == "direct") {
                std::cout << ", SEM reconvergencia (buraco negro permanente)";
            } else {
                std::cout << ", relay inalcancavel ate o fim (sem rota"
                             " alternativa para uma folha)";
            }

            if (failureEndS > event.atSeconds + convergenceS && failureEndS < simTime) {
                Simulator::Schedule(Seconds(failureEndS), &ApplyLinkLoss, targetDevices, 0.0,
                                    "RESTAURACAO", (event.target=="direct") ? 1 : 2,
                                                (event.target=="direct") ? 0 : 2);
                Simulator::Schedule(Seconds(failureEndS), &RestoreNode, node, event.target);
                Simulator::Schedule(Seconds(failureEndS), &ReconvergeRouting);
            }
            std::cout << "\n";
        }
    }

    std::cout << "==========================================================\n"
              << "  ExitLag sobre topologia BRITE -- selecao por AG\n"
              << "----------------------------------------------------------\n"
              << "  AG: pop=" << gaPopSize << "  gens=" << gaGens
              << "  hist=" << gaHistory << "\n"
              << "  Caminhos: 0=Direct (BGP)  1=PoP1  2=PoP2\n"
              << "  Gargalos: "
              << (bottleneckCapacity.empty()
                    ? std::string("capacidades heterogeneas do BRITE")
                    : "equalizados em " + bottleneckCapacity)
              << "\n"
              << "  Politica do trafego: "
              << PolicyToText(PolicyFromText(policyName))
              << (PolicyFromText(policyName) == Policy::STATIC
                    ? " -> PoP" + std::to_string(fixedPath) : "")
              << "\n"
              << "  Perda independente (erro, sem atraso): direto="
              << directBaseLossRate << " pop1=" << pop1BaseLossRate
              << " pop2=" << pop2BaseLossRate << "\n"
              << "  Metricas da selecao: tempo de ida e volta, jitter "
                 "e perda (sem carimbo do servidor)\n"
              << "  Degradacao do caminho direto: t=" << directDelayStartS
              << "s a " << directDelayEndS << "s (+" << directDelayExtraMs
              << "ms, " << (directLossRate * 100) << "% perda)\n"
              << "==========================================================\n\n";

    FlowMonitorHelper fmHelper;
    Ptr<FlowMonitor> monitor = fmHelper.InstallAll();

    Simulator::Stop(Seconds(simTime + 2));
    Simulator::Run();

    monitor->CheckForLostPackets();
    monitor->SerializeToXmlFile("resultados-overlay.xml", true, true);

    std::cout << "\nServidor: " << serverApp->GetReceived()
              << " pacotes de dados recebidos\n";
    for (auto& entry : serverApp->WinsByPath())
        std::cout << "   path " << (int)entry.first << ": " << entry.second << " pkts\n";
    std::cout << "Relays encaminharam -> PoP1: " << relay1Node->GetDataForwarded()
              << " dados / " << relay1Node->GetProbesForwarded() << " probes"
              << "   PoP2: " << relay2Node->GetDataForwarded()
              << " dados / " << relay2Node->GetProbesForwarded() << " probes\n";

    Simulator::Destroy();
    return 0;
}
